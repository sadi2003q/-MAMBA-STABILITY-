"""
Progressive Horizon Training: how Tether is trained.

The idea in three lines
-----------------------
    1. Train on CHAINED prediction: the model is fed its own predictions, exactly as it will be used.
    2. Start with SHORT chains and make them longer, epoch by epoch (easy lessons first):
           horizon_start (5 steps)  ->  grows evenly  ->  horizon_final (50 steps) by epoch horizon_growth_epochs (25)
    3. Also add a one-step loss (weight one_step_loss_weight = 0.5), so every single step stays accurate.

The loss for one batch:
    loss = mean squared error of the chained prediction (over `chain length` steps)
         + one_step_loss_weight x mean squared error of the one-step predictions (true state fed every step)

Everything is in normalised units (numbers of about size 1).

Other parts of the recipe (all knobs in config.yaml, training block):
    - Adam optimiser, learning rate 0.002, small weight decay 0.00001 on weight matrices only
    - learning rate: a few warm-up epochs, then a smooth cosine curve down to 1% of the peak
    - gradient clipping at 1.0 (stops one bad batch from making a huge change)
    - after every epoch, the validation loss (50-step chained error) is measured, and the weights with the
      LOWEST validation loss are kept at the end
"""

import copy
import math
import os
import random
import time

import numpy as np
import torch

from tether.console import progress_bar
from tether.model import build_model


# ==========================================================================================================
# Seeds
# ==========================================================================================================
def set_seed(seed):
    """
    Fix every random number generator, so a run can be repeated exactly.

    Parameters
    ----------
    seed : int

    Example
    -------
        set_seed(0)
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ==========================================================================================================
# Optimiser and learning-rate schedule
# ==========================================================================================================
def make_optimiser(model, training_settings):
    """
    Build the Adam optimiser.

    Weight decay (a small pull of the weights towards zero) is used ONLY for weight matrices.
    Biases and single vectors (anything with fewer than 2 dimensions) get no weight decay.

    Parameters
    ----------
    model : TetherModel
    training_settings : dict
        The training block of config.yaml.

    Returns
    -------
    torch.optim.Adam
    """
    # Step 1: sort the parameters into two lists
    with_decay = []
    without_decay = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2:
            without_decay.append(parameter)
        else:
            with_decay.append(parameter)

    # Step 2: one group per list
    group_with_decay = {"params": with_decay, "weight_decay": float(training_settings["weight_decay"])}
    group_without_decay = {"params": without_decay, "weight_decay": 0.0}

    # Step 3: Adam
    optimiser = torch.optim.Adam([group_with_decay, group_without_decay],
                                 lr=float(training_settings["learning_rate"]))
    return optimiser


def make_learning_rate_schedule(optimiser, training_settings):
    """
    Warm-up, then a cosine curve down to a small final value.

    The learning rate in epoch e = learning_rate x factor(e):
        warm-up epochs:   factor = (e + 1) / (warmup_epochs + 1)            -> 0.25, 0.50, 0.75 for 3 epochs
        after warm-up:    factor goes smoothly from 1.0 down to final_learning_rate_fraction

    Parameters
    ----------
    optimiser : torch.optim.Adam
    training_settings : dict

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR   call .step() once at the end of every epoch
    """
    total_epochs = int(training_settings["epochs"])
    warmup_epochs = int(training_settings["warmup_epochs"])
    final_fraction = float(training_settings["final_learning_rate_fraction"])

    def factor_for_epoch(epoch):
        # Part A: warm-up
        if epoch < warmup_epochs:
            factor = (epoch + 1) / (warmup_epochs + 1)
            return factor

        # Part B: how far through the cosine part are we? (0.0 at its start, 1.0 at the end)
        epochs_after_warmup = epoch - warmup_epochs
        cosine_length = max(1, total_epochs - warmup_epochs)
        progress = epochs_after_warmup / cosine_length
        progress = min(1.0, progress)

        # Part C: half a cosine wave: 1 + cos goes from 2 down to 0
        one_plus_cosine = 1.0 + math.cos(math.pi * progress)

        # Part D: squeeze it so the factor goes from 1.0 down to final_fraction
        scale = (1.0 - final_fraction) * 0.5
        factor = final_fraction + scale * one_plus_cosine
        return factor

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, factor_for_epoch)
    return schedule


# ==========================================================================================================
# Progressive Horizon Training: the chain length for each epoch
# ==========================================================================================================
def chain_length_for_epoch(epoch, horizon_start, horizon_final, growth_epochs):
    """
    How many steps to chain in this epoch.

    The chain length grows evenly from horizon_start (epoch 0) to horizon_final (epoch growth_epochs),
    and stays at horizon_final after that.

    Parameters
    ----------
    epoch : int
        Counting from 0.
    horizon_start, horizon_final, growth_epochs : int

    Returns
    -------
    int

    Example
    -------
        chain_length_for_epoch(0, 5, 50, 25)     # 5
        chain_length_for_epoch(10, 5, 50, 25)    # 23
        chain_length_for_epoch(40, 5, 50, 25)    # 50
    """
    growth_epochs = max(1, int(growth_epochs))

    # Step 1: fraction of the growth done so far (0.0 at the start, 1.0 from growth_epochs on)
    fraction_done = epoch / growth_epochs
    fraction_done = min(1.0, fraction_done)

    # Step 2: the length at this fraction, rounded to a whole number of steps
    length = horizon_start + (horizon_final - horizon_start) * fraction_done
    length = int(round(length))

    return length


# ==========================================================================================================
# Losses
# ==========================================================================================================
def mean_squared_error(prediction, target):
    """
    Average of the squared differences (over every number in the tensors).

    Example
    -------
        mean_squared_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0]))    # 2.0
    """
    difference = prediction - target
    squared = difference ** 2
    return torch.mean(squared)


def chained_loss(model, window_states, window_inputs, context_steps, chain_length):
    """
    Chained-prediction loss for a batch of windows.

    The chain starts at the TRUE state at position `context_steps` of each window and predicts the next
    `chain_length` states, feeding its own predictions back in.

    Parameters
    ----------
    model : TetherModel
    window_states : tensor [batch, window length + 1, number_of_states]   normalised
    window_inputs : tensor [batch, window length, number_of_inputs]         normalised
    context_steps : int
    chain_length : int

    Returns
    -------
    tensor (one number): the loss
    """
    # Step 1: the true start, the inputs along the chain, and the true future
    start_state = window_states[:, context_steps]
    controls = window_inputs[:, context_steps:context_steps + chain_length]
    true_future = window_states[:, context_steps + 1:context_steps + 1 + chain_length]

    # Step 2: chained prediction
    predictions, _ = model.chained(start_state, controls, chain_length)

    # Step 3: how far off
    loss = mean_squared_error(predictions, true_future)
    return loss


def one_step_loss(model, window_states, window_inputs):
    """
    One-step loss: at EVERY position of the window, the model gets the TRUE state and predicts the next one.

    Parameters
    ----------
    model : TetherModel
    window_states : tensor [batch, window length + 1, number_of_states]
    window_inputs : tensor [batch, window length, number_of_inputs]

    Returns
    -------
    tensor (one number): the loss
    """
    # Step 1: true states 0 .. T-1 go in, states 1 .. T are the targets
    true_now = window_states[:, :-1]
    true_next = window_states[:, 1:]

    # Step 2: predict, then keep the predictions safe
    prediction = model.one_step(true_now, window_inputs)
    safe_prediction, _ = model.keep_safe(prediction)

    # Step 3: how far off
    loss = mean_squared_error(safe_prediction, true_next)
    return loss


def training_loss(model, window_states, window_inputs, context_steps, chain_length, one_step_weight):
    """
    The loss used to train:  chained loss  +  one_step_weight x one-step loss.

    Parameters
    ----------
    model : TetherModel
    window_states, window_inputs : tensors (a batch of windows)
    context_steps : int
    chain_length : int
        This epoch's chain length (from chain_length_for_epoch).
    one_step_weight : float
        0 switches the one-step part off.

    Returns
    -------
    tensor (one number)
    """
    loss = chained_loss(model, window_states, window_inputs, context_steps, chain_length)

    if one_step_weight > 0:
        extra = one_step_loss(model, window_states, window_inputs)
        loss = loss + one_step_weight * extra

    return loss


@torch.no_grad()
def validation_loss(model, dataset, context_steps, horizon_final, device, batch_size=512):
    """
    Chained loss over the FULL training horizon (horizon_final) on the validation windows.
    No one-step part. Used to pick the best epoch.

    Parameters
    ----------
    model : TetherModel
    dataset : dict from build_dataset()
    context_steps, horizon_final : int
    device : torch.device
    batch_size : int

    Returns
    -------
    float   (infinity if any batch gives a non-finite loss)
    """
    model.eval()

    all_states = dataset["validation_states"]
    all_inputs = dataset["validation_inputs"]
    number_of_windows = all_states.shape[0]

    total = 0.0
    counted = 0
    for start in range(0, number_of_windows, batch_size):
        # Step 1: one batch
        states = all_states[start:start + batch_size].to(device)
        inputs = all_inputs[start:start + batch_size].to(device)

        # Step 2: its loss
        loss = chained_loss(model, states, inputs, context_steps, horizon_final)
        value = float(loss)

        if not math.isfinite(value):
            return float("inf")

        # Step 3: add it, weighted by the number of windows in the batch
        windows_in_batch = states.shape[0]
        total = total + value * windows_in_batch
        counted = counted + windows_in_batch

    return total / counted


# ==========================================================================================================
# The training run
# ==========================================================================================================
def train_tether(system, dataset, device, log, quick=False):
    """
    Train one Tether model with Progressive Horizon Training.

    Parameters
    ----------
    system : System
    dataset : dict from build_dataset()
    device : torch.device
    log : ConsoleLog
    quick : bool
        True = code check only (2 epochs).

    Returns
    -------
    model : TetherModel
        With the weights of the epoch that had the lowest validation loss.
    record : dict
        "rows"           one dictionary per epoch (epoch, train loss, validation loss, chain length, ...)
        "best_epoch"     the epoch whose weights were kept
        "best_validation_loss"
        "minutes"        training time
        "diverged"       True if training blew up
        "bad_batches"    batches skipped because of non-finite numbers

    Example
    -------
        model, record = train_tether(system, dataset, torch.device("cpu"), log)
    """
    settings = system.settings["training"]

    # ------------------------------------------------------------------
    # Step 1: the knobs
    # ------------------------------------------------------------------
    seed = int(settings["seed"])
    epochs = int(settings["epochs"])
    if quick:
        epochs = 2
    batch_size = int(settings["batch_size"])
    gradient_clip = float(settings["gradient_clip"])
    max_bad_fraction = float(settings["max_bad_batch_fraction"])
    context_steps = int(settings["context_steps"])
    horizon_start = int(settings["horizon_start"])
    horizon_final = int(settings["horizon_final"])
    growth_epochs = int(settings["horizon_growth_epochs"])
    one_step_weight = float(settings["one_step_loss_weight"])

    # ------------------------------------------------------------------
    # Step 2: model, optimiser, schedule, shuffling (the seed first, so the start is repeatable)
    # ------------------------------------------------------------------
    set_seed(seed)
    model = build_model(system).to(device)
    model.set_increment_scale(dataset["increment_spread"])

    optimiser = make_optimiser(model, settings)
    schedule = make_learning_rate_schedule(optimiser, settings)
    shuffle_generator = torch.Generator().manual_seed(seed)

    train_states = dataset["train_states"]
    train_inputs = dataset["train_inputs"]
    number_of_windows = train_states.shape[0]

    # ------------------------------------------------------------------
    # Step 3: what we keep track of
    # ------------------------------------------------------------------
    rows = []
    best_validation = float("inf")
    best_weights = None
    best_epoch = 0
    bad_batches_total = 0
    diverged = False
    seconds_total = 0.0

    bar = progress_bar(epochs, "Training Tether", "epoch")

    # ------------------------------------------------------------------
    # Step 4: the epochs
    # ------------------------------------------------------------------
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()

        # 4a: this epoch's chain length (Progressive Horizon Training)
        chain_length = chain_length_for_epoch(epoch, horizon_start, horizon_final, growth_epochs)
        chain_length = min(chain_length, horizon_final)
        chain_length = max(1, chain_length)

        # 4b: a new random order of the windows
        shuffled_order = torch.randperm(number_of_windows, generator=shuffle_generator)

        loss_sum = 0.0
        batches = 0
        bad_batches = 0

        # 4c: one batch at a time
        for start in range(0, number_of_windows, batch_size):
            batch_indices = shuffled_order[start:start + batch_size]
            states = train_states[batch_indices].to(device)
            inputs = train_inputs[batch_indices].to(device)

            # forward pass: the loss
            optimiser.zero_grad(set_to_none=True)
            loss = training_loss(model, states, inputs, context_steps, chain_length, one_step_weight)
            batches = batches + 1

            # a non-finite loss -> skip this batch
            if not torch.isfinite(loss):
                bad_batches = bad_batches + 1
                continue

            # backward pass: the gradients
            loss.backward()

            # a non-finite gradient anywhere -> throw the gradients away and skip this batch
            gradients_ok = True
            for parameter in model.parameters():
                if parameter.grad is None:
                    continue
                if not torch.isfinite(parameter.grad).all():
                    gradients_ok = False
                    break
            if not gradients_ok:
                bad_batches = bad_batches + 1
                optimiser.zero_grad(set_to_none=True)
                continue

            # limit the gradient size, then update the weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimiser.step()

            # .detach().item() reads the plain number without its gradient history (no warning)
            loss_sum = loss_sum + loss.detach().item()

        # 4d: end of the epoch: lower the learning rate
        schedule.step()
        bad_batches_total = bad_batches_total + bad_batches

        # 4e: did training blow up?
        if batches == 0:
            diverged = True
        elif bad_batches / batches > max_bad_fraction:
            diverged = True

        # 4f: validation loss, and keep the best weights
        if diverged:
            validation = float("inf")
        else:
            validation = validation_loss(model, dataset, context_steps, horizon_final, device)

        if math.isfinite(validation) and validation < best_validation:
            best_validation = validation
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1

        # 4g: the numbers for this epoch
        good_batches = max(1, batches - bad_batches)
        train_loss = loss_sum / good_batches
        epoch_seconds = time.time() - epoch_start
        seconds_total = seconds_total + epoch_seconds

        row = {}
        row["epoch"] = epoch + 1
        row["chain_length"] = chain_length
        row["train_loss"] = train_loss
        row["validation_loss"] = validation
        row["learning_rate"] = optimiser.param_groups[0]["lr"]
        row["bad_batches"] = bad_batches
        row["seconds"] = round(epoch_seconds, 2)
        rows.append(row)

        bar.set_postfix(chain=chain_length, loss=f"{train_loss:.2e}", val=f"{validation:.2e}")
        bar.update(1)
        log.detail(f"epoch {epoch + 1}: chain length {chain_length}, train loss {train_loss:.4e}, "
                   f"validation loss {validation:.4e}, bad batches {bad_batches}")

        if diverged:
            log.say("  Training blew up (too many non-finite batches). Stopping early.")
            break

    bar.close()

    # ------------------------------------------------------------------
    # Step 5: go back to the best weights
    # ------------------------------------------------------------------
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()

    record = {}
    record["rows"] = rows
    record["best_epoch"] = best_epoch
    record["best_validation_loss"] = best_validation
    record["minutes"] = seconds_total / 60.0
    record["diverged"] = diverged
    record["bad_batches"] = bad_batches_total

    return model, record
