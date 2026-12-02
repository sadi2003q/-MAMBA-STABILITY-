"""
Chained prediction for any number of steps, and the test of how far ahead Tether stays accurate.

Two things live here:

1. predict(...)          -> use a trained model: give a start state and the future control inputs,
                            get back the predicted states (physical units). Any number of steps.

2. test_horizons(...)    -> the test reported in the results: for every horizon in
                            prediction.horizons_to_test (for example 10, 20, 50, 100 steps), cut the TEST
                            trajectory into windows, predict that many steps by chaining, and measure the error.

The error numbers (physical units, all states together)
--------------------------------------------------------
    error at step k     root-mean-square error of the prediction k steps ahead, over every test window
    chained error       root-mean-square error averaged over ALL steps 1 .. horizon
                        (this is the "50-step chained error" of the earlier results when horizon = 50)

The model was trained up to training.horizon_final steps (50 for Van der Pol). Testing at 100 steps shows
whether ONE trained model still works further ahead than it was trained for.
"""

import math

import numpy as np
import torch

from tether.console import progress_bar
from tether.make_data import cut_windows


# ==========================================================================================================
# 1. Use a trained model
# ==========================================================================================================
@torch.no_grad()
def predict(model, normaliser, start_state, controls, device):
    """
    Chained prediction in PHYSICAL units, for any number of steps.

    Parameters
    ----------
    model : TetherModel
        A trained model (from load_model or train_tether).
    normaliser : Normaliser
        The normalisation numbers saved with the model.
    start_state : list or NumPy array, length number_of_states
        Where the system is now (physical units).
    controls : NumPy array [steps, number_of_inputs]
        The control input for every future step (physical units).
    device : torch.device

    Returns
    -------
    NumPy array [steps, number_of_states]
        The predicted state after step 1, 2, ..., steps (physical units).

    Example
    -------
        future_pushes = np.zeros((100, 1))
        path = predict(model, normaliser, [1.0, 0.0], future_pushes, torch.device("cpu"))
        print(path.shape)     # (100, 2)
    """
    model.eval()

    start_state = np.array(start_state, dtype=float)
    controls = np.array(controls, dtype=float)
    steps = controls.shape[0]

    # Step 1: normalise, then make tensors with a batch size of 1
    start_normalised = normaliser.normalise_states(start_state)
    controls_normalised = normaliser.normalise_inputs(controls)

    start_tensor = torch.tensor(start_normalised, dtype=torch.float32, device=device).reshape(1, -1)
    controls_tensor = torch.tensor(controls_normalised, dtype=torch.float32, device=device)
    controls_tensor = controls_tensor.reshape(1, steps, -1)

    # Step 2: chained prediction
    predictions, _ = model.chained(start_tensor, controls_tensor, steps)

    # Step 3: back to physical units, as a NumPy array without the batch dimension
    predictions_physical = normaliser.physical_states(predictions)
    return predictions_physical[0].cpu().numpy()


# ==========================================================================================================
# 2. The horizon test
# ==========================================================================================================
@torch.no_grad()
def errors_for_one_horizon(model, state_windows, input_windows, normaliser, context_steps, horizon, device,
                           batch_size=512):
    """
    Chained prediction over every test window for ONE horizon, and its errors.

    Parameters
    ----------
    model : TetherModel
    state_windows : tensor [windows, context_steps + horizon + 1, number_of_states]   normalised
    input_windows : tensor [windows, context_steps + horizon, number_of_inputs]         normalised
    normaliser : Normaliser
    context_steps, horizon : int
    device : torch.device
    batch_size : int

    Returns
    -------
    dict with
        "horizon", "windows"
        "error_per_step"   list, one number per step 1 .. horizon
        "one_step_error"   error at step 1
        "final_step_error" error at the last step
        "chained_error"    error averaged over all steps
        "windows_hit_clamp" windows whose prediction ran away and had to be clamped
        "ran_away"         True if any window ran away or gave non-finite numbers
    """
    model.eval()

    number_of_windows = state_windows.shape[0]
    number_of_states = state_windows.shape[2]

    # Step 1: running sums of squared errors, one per step (64-bit for accuracy)
    squared_sum_per_step = torch.zeros(horizon, dtype=torch.float64)
    count = 0
    windows_hit_clamp = 0
    found_non_finite = False

    for start in range(0, number_of_windows, batch_size):
        # Step 2: one batch of windows
        states = state_windows[start:start + batch_size].to(device)
        inputs = input_windows[start:start + batch_size].to(device)

        # Step 3: chained prediction from the true state at position context_steps
        start_state = states[:, context_steps]
        controls = inputs[:, context_steps:context_steps + horizon]
        truth = states[:, context_steps + 1:context_steps + 1 + horizon]
        predictions, hit_clamp = model.chained(start_state, controls, horizon)

        # Step 4: the error in PHYSICAL units
        predictions_physical = normaliser.physical_states(predictions)
        truth_physical = normaliser.physical_states(truth)
        error = (predictions_physical - truth_physical).double().cpu()

        if not torch.isfinite(error).all():
            found_non_finite = True
            error = torch.nan_to_num(error, nan=0.0, posinf=0.0, neginf=0.0)

        # Step 5: add the squared errors, per step (summed over windows and states)
        squared = error ** 2
        squared_sum_per_step = squared_sum_per_step + squared.sum(dim=(0, 2))
        count = count + error.shape[0] * number_of_states
        windows_hit_clamp = windows_hit_clamp + int(hit_clamp.sum())

    # Step 6: root-mean-square error per step
    error_per_step = torch.sqrt(squared_sum_per_step / count).numpy()

    # Step 7: averaged over all steps
    total_squared = float(squared_sum_per_step.sum())
    chained_error = math.sqrt(total_squared / (count * horizon))

    result = {}
    result["horizon"] = int(horizon)
    result["windows"] = int(number_of_windows)
    result["error_per_step"] = error_per_step.tolist()
    result["one_step_error"] = float(error_per_step[0])
    result["final_step_error"] = float(error_per_step[-1])
    result["chained_error"] = float(chained_error)
    result["windows_hit_clamp"] = int(windows_hit_clamp)
    result["ran_away"] = bool(windows_hit_clamp > 0 or found_non_finite)
    return result


def test_horizons(model, system, dataset, device, quick=False, show_progress=False):
    """
    The horizon test: chained error at every horizon in prediction.horizons_to_test.

    Each horizon gets its OWN test windows (length context_steps + horizon, cut from the test trajectory),
    so the 50-step result uses exactly the same windows as the earlier experiments.

    Parameters
    ----------
    model : TetherModel
    system : System
    dataset : dict from build_dataset()
    device : torch.device
    quick : bool
        True = only a few windows (code check).
    show_progress : bool
        True = show a progress bar (one step per horizon).

    Returns
    -------
    list of dicts, one per horizon (see errors_for_one_horizon), in the order of horizons_to_test

    Example
    -------
        results = test_horizons(model, system, dataset, torch.device("cpu"))
        for one in results:
            print(one["horizon"], one["chained_error"])
    """
    training_settings = system.settings["training"]
    prediction_settings = system.settings["prediction"]

    context_steps = int(training_settings["context_steps"])
    stride = int(training_settings["window_stride"])
    data_seed = int(system.settings["data"]["data_seed"])

    if quick:
        max_windows = 128
    else:
        max_windows = int(prediction_settings["max_test_windows"])

    test_states, test_inputs = dataset["trajectories"]["test"]
    normaliser = dataset["normaliser"]

    horizons = prediction_settings["horizons_to_test"]
    if show_progress:
        bar = progress_bar(len(horizons), "Testing", "horizon")

    all_results = []
    for horizon in horizons:
        horizon = int(horizon)

        # Step 1: test windows for this horizon (the same window-choosing seed as for training)
        window_rng = np.random.default_rng(data_seed + 1)
        state_windows, input_windows = cut_windows(
            test_states, test_inputs, normaliser, context_steps + horizon, stride, max_windows, window_rng)

        # Step 2: predict and measure
        result = errors_for_one_horizon(model, state_windows, input_windows, normaliser, context_steps,
                                        horizon, device)
        all_results.append(result)
        if show_progress:
            bar.update(1)

    if show_progress:
        bar.close()

    return all_results


# ==========================================================================================================
# 3. One example for the pictures
# ==========================================================================================================
def example_prediction(model, system, dataset, device, steps):
    """
    One example from the middle of the test trajectory: the true path and Tether's chained prediction.

    Parameters
    ----------
    model : TetherModel
    system : System
    dataset : dict from build_dataset()
    device : torch.device
    steps : int
        How many steps to predict (the longest tested horizon).

    Returns
    -------
    dict with
        "true_states"       NumPy [steps + 1, number_of_states]   row 0 = the start
        "predicted_states"  NumPy [steps + 1, number_of_states]   row 0 = the same start
        "controls"          NumPy [steps, number_of_inputs]
    """
    test_states, test_inputs = dataset["trajectories"]["test"]
    normaliser = dataset["normaliser"]

    # Step 1: a starting point in the middle of the test trajectory
    start_index = len(test_inputs) // 2
    if start_index + steps >= len(test_inputs):
        start_index = len(test_inputs) - steps - 1

    start_state = test_states[start_index]
    controls = test_inputs[start_index:start_index + steps]
    true_future = test_states[start_index:start_index + steps + 1]

    # Step 2: Tether's chained prediction
    predicted_future = predict(model, normaliser, start_state, controls, device)

    # Step 3: put the start in front, so both paths begin at the same point
    predicted_with_start = np.concatenate([start_state.reshape(1, -1), predicted_future], axis=0)

    example = {}
    example["true_states"] = true_future
    example["predicted_states"] = predicted_with_start
    example["controls"] = controls
    return example
