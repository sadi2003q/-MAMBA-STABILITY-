"""
The Tether predictor.

What it does
------------
Given the current state and the current control input, Tether predicts the CHANGE of the state over one
time step (the "increment"):

    next state = current state + increment

For a prediction many steps ahead, the prediction is fed back in as the next "current state"
("chained prediction"). Tether has NO memory: every step depends only on the current state and input.

How the increment is computed (all numbers are normalised, about size 1)
-------------------------------------------------------------------------
    model input   =  [state, control input, 0]                     (the 0 is explained below)

    features      =  input layer(model input)                       a plain linear layer: 4 numbers -> 12
    features      =  gated feed-forward layer 1(features)
    features      =  gated feed-forward layer 2(features)

    increment     =  output layer(features)  +  anchor(model input)
    increment     =  increment x increment_scale

    1. Gated feed-forward layer: lets the model multiply features with each other, so it can build terms
       like position^2 x velocity (Van der Pol needs them). It adds its result to its input (a "residual
       connection"), so a layer that has learned nothing passes its input through unchanged.
    2. Anchor: a straight linear path from [state, input] to the increment. For Van der Pol it can
       represent the straight-line part of one Euler step exactly, so the layers only learn the curved part.
       It starts at zero.
    3. Increment scale: the typical size of one true step-to-step change (from the training data).
       The model's raw output then has size about 1, which makes training easier.

The extra 0 in the model input
------------------------------
The earlier experiments used one more input column, an "empty slot" marker, for another prediction style
(direct prediction). Tether never uses that style, so the marker is always 0 and has no effect on any
prediction. It is kept ONLY so the starting weights for seed 0 are drawn in exactly the same order as before,
which lets you reproduce the earlier results number for number (3,286 parameters for Van der Pol).

Sizes for Van der Pol (config.yaml, model block)
------------------------------------------------
    width        = 12    features that flow between the layers
    layers       = 2     gated feed-forward layers
    hidden_width = 44    width inside each gated feed-forward layer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================================================================
# Root-mean-square normalisation
# ==========================================================================================================
class RootMeanSquareNorm(nn.Module):
    """
    Divides the feature vector by its root-mean-square size, then multiplies by a learned weight.
    This keeps the numbers inside the layers at a steady size.

    Parameters
    ----------
    width : int
        Number of features.
    small_number : float
        Added inside the square root so we never divide by zero.

    Example
    -------
        norm = RootMeanSquareNorm(12)
        out = norm(torch.randn(5, 12))     # same shape, about size 1
    """

    def __init__(self, width, small_number=1e-5):
        super().__init__()
        self.eps = small_number
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, features):
        # Step 1: square every feature
        squared = features.pow(2)

        # Step 2: average over the features (one number per row)
        mean_of_squares = squared.mean(-1, keepdim=True)

        # Step 3: 1 / square root of that average
        one_over_size = torch.rsqrt(mean_of_squares + self.eps)

        # Step 4: scale the features, then apply the learned weight
        normalised = features * one_over_size
        normalised = normalised * self.weight

        return normalised


# ==========================================================================================================
# One gated feed-forward layer
# ==========================================================================================================
class GatedFeedForwardLayer(nn.Module):
    """
    One gated feed-forward layer (also called "SwiGLU"):

        out = features + shrink( SiLU(gate part) x value part )
        where [gate part, value part] = expand( normalise(features) )

    The product "gate part x value part" is what lets the model multiply features together.

    Parameters
    ----------
    width : int
        Features in and out (12 for Van der Pol).
    hidden_width : int
        Width inside the layer (44 for Van der Pol).

    Example
    -------
        layer = GatedFeedForwardLayer(12, 44)
        out = layer(torch.randn(5, 12))       # shape [5, 12]
    """

    def __init__(self, width, hidden_width):
        super().__init__()

        # Keep these three lines in this order: each draws random starting weights,
        # and the order decides the exact starting weights for a given seed.
        self.norm = RootMeanSquareNorm(width)
        self.expand = nn.Linear(width, 2 * hidden_width, bias=False)     # makes both parts at once
        self.shrink = nn.Linear(hidden_width, width, bias=False)

    def forward(self, features):
        # Step 1: normalise
        normalised = self.norm(features)

        # Step 2: make the gate part and the value part (each hidden_width wide)
        both_parts = self.expand(normalised)
        gate_part, value_part = both_parts.chunk(2, dim=-1)

        # Step 3: the gate: SiLU(gate part) multiplied by the value part
        gated = F.silu(gate_part) * value_part

        # Step 4: back to `width` features, added to the input (residual connection)
        change = self.shrink(gated)
        output = features + change

        return output


# ==========================================================================================================
# The Tether model
# ==========================================================================================================
class TetherModel(nn.Module):
    """
    The Tether predictor: input layer -> gated feed-forward layers -> output layer + anchor.

    Parameters
    ----------
    number_of_states : int
        2 for Van der Pol (position, velocity).
    number_of_inputs : int
        1 for Van der Pol (push).
    width : int
        Features between the layers.
    layers : int
        Number of gated feed-forward layers.
    hidden_width : int
        Width inside each gated feed-forward layer.
    state_clamp : float
        Safety limit (normalised units): predictions are kept between -state_clamp and +state_clamp,
        so a model that runs away still gives finite numbers.

    Example
    -------
        model = TetherModel(number_of_states=2, number_of_inputs=1)
        state = torch.zeros(5, 2)        # 5 examples
        control = torch.zeros(5, 1)
        next_state = model.one_step(state, control)
    """

    def __init__(self, number_of_states, number_of_inputs, width=12, layers=2, hidden_width=44,
                 state_clamp=50.0):
        super().__init__()

        # Step 1: remember the sizes
        self.number_of_states = int(number_of_states)
        self.number_of_inputs = int(number_of_inputs)
        self.state_clamp = float(state_clamp)

        # the model input is [state, control input, empty-slot marker 0]
        input_size = self.number_of_states + self.number_of_inputs + 1

        # Step 2: the layers. Keep this order: input layer, gated layers, output layer, anchor.
        # (each draws random starting weights; the order decides the exact starting weights for a seed)
        self.input_layer = nn.Linear(input_size, width)

        layer_list = []
        for _ in range(int(layers)):
            layer_list.append(GatedFeedForwardLayer(width, int(hidden_width)))
        self.layers = nn.ModuleList(layer_list)

        self.output_layer = nn.Linear(width, self.number_of_states)

        # Step 3: the anchor: a straight linear path, starting at exactly zero
        self.anchor = nn.Linear(input_size, self.number_of_states, bias=False)
        nn.init.zeros_(self.anchor.weight)

        # Step 4: the increment scale (set from the training data with set_increment_scale)
        # A "buffer" is saved with the model but is not trained.
        self.register_buffer("increment_scale", torch.ones(self.number_of_states))

    # ------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def set_increment_scale(self, scale):
        """
        Store the typical size of one true step-to-step change (normalised units, one number per state).

        Parameters
        ----------
        scale : NumPy array or list, length number_of_states
        """
        scale_tensor = torch.as_tensor(scale, dtype=self.increment_scale.dtype)
        self.increment_scale.copy_(scale_tensor)

    # ------------------------------------------------------------------------------------------------------
    def make_model_input(self, state, control):
        """
        Glue the state, the control input and the empty-slot marker (0) together.

        Parameters
        ----------
        state : tensor [..., number_of_states]
        control : tensor [..., number_of_inputs]

        Returns
        -------
        tensor [..., number_of_states + number_of_inputs + 1]
        """
        empty_slot_marker = torch.full_like(state[..., :1], 0.0)
        model_input = torch.cat([state, control, empty_slot_marker], dim=-1)
        return model_input

    def features(self, model_input):
        """
        Run the input layer and the gated feed-forward layers.

        Parameters
        ----------
        model_input : tensor [..., input_size]

        Returns
        -------
        tensor [..., width]
        """
        # Step 1: input layer
        features = self.input_layer(model_input)

        # Step 2: the gated feed-forward layers, one after another
        for layer in self.layers:
            features = layer(features)

        return features

    def increment(self, features, model_input):
        """
        The predicted change of the state over one step.

            increment = (output layer(features) + anchor(model input)) x increment_scale

        Parameters
        ----------
        features : tensor [..., width]
        model_input : tensor [..., input_size]

        Returns
        -------
        tensor [..., number_of_states]
        """
        # Step 1: the learned part
        change = self.output_layer(features)

        # Step 2: plus the straight-line anchor
        change = change + self.anchor(model_input)

        # Step 3: back to the size of a real step-to-step change
        change = change * self.increment_scale

        return change

    # ------------------------------------------------------------------------------------------------------
    def keep_safe(self, states):
        """
        Replace "not a number" and infinite values, and clamp to [-state_clamp, +state_clamp].

        Parameters
        ----------
        states : tensor [..., number_of_states]

        Returns
        -------
        safe_states : tensor, same shape
        was_unsafe : tensor of True/False [...]  -> True where a value had to be changed
        """
        # Step 1: which rows had a bad or too-large value?
        not_finite = (~torch.isfinite(states)).any(-1)
        too_large = (states.abs() > self.state_clamp).any(-1)
        was_unsafe = not_finite | too_large

        # Step 2: replace bad values, then clamp
        safe_states = torch.nan_to_num(states, nan=0.0, posinf=self.state_clamp, neginf=-self.state_clamp)
        safe_states = safe_states.clamp(-self.state_clamp, self.state_clamp)

        return safe_states, was_unsafe

    # ------------------------------------------------------------------------------------------------------
    def one_step(self, state, control):
        """
        One-step prediction from the TRUE current state (no clamp, no chaining).
        Works for one step [batch, ...] or for many steps at once [batch, steps, ...].

        Parameters
        ----------
        state : tensor [..., number_of_states]
        control : tensor [..., number_of_inputs]

        Returns
        -------
        tensor [..., number_of_states]   the predicted next state

        Example
        -------
            next_state = model.one_step(torch.zeros(5, 2), torch.zeros(5, 1))
        """
        model_input = self.make_model_input(state, control)
        features = self.features(model_input)
        next_state = state + self.increment(features, model_input)
        return next_state

    def chained(self, start_state, controls, steps):
        """
        Chained prediction: start from a true state, then feed every prediction back in.

        Parameters
        ----------
        start_state : tensor [batch, number_of_states]
            The true state at the start (normalised).
        controls : tensor [batch, at least `steps`, number_of_inputs]
            The control input for every step (normalised).
        steps : int
            How many steps to predict.

        Returns
        -------
        predictions : tensor [batch, steps, number_of_states]
            Predicted state after step 1, 2, ..., steps.
        hit_clamp : tensor of True/False [batch]
            True for a row whose prediction ever had to be clamped (it ran away).

        Example
        -------
            predictions, hit = model.chained(torch.zeros(5, 2), torch.zeros(5, 50, 1), 50)
        """
        current_state = start_state
        hit_clamp = torch.zeros(start_state.shape[0], dtype=torch.bool, device=start_state.device)

        all_predictions = []
        for k in range(steps):
            # Step 1: model input for this step: the CURRENT (predicted) state and this step's input
            model_input = self.make_model_input(current_state, controls[:, k])

            # Step 2: predicted change
            features = self.features(model_input)
            change = self.increment(features, model_input)

            # Step 3: next state, kept safe
            next_state, was_unsafe = self.keep_safe(current_state + change)
            hit_clamp = hit_clamp | was_unsafe

            # Step 4: the prediction becomes the current state for the next step
            all_predictions.append(next_state)
            current_state = next_state

        predictions = torch.stack(all_predictions, dim=1)
        return predictions, hit_clamp


# ==========================================================================================================
# Helpers: size, saving and loading
# ==========================================================================================================
def count_parameters(model):
    """
    Number of trainable numbers in the model.

    Example
    -------
        count_parameters(TetherModel(2, 1))     # 3286
    """
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total = total + parameter.numel()
    return total


def build_model(system):
    """
    Build a fresh (untrained) Tether model with the sizes from config.yaml.

    Parameters
    ----------
    system : System

    Returns
    -------
    TetherModel
    """
    model_settings = system.settings["model"]
    training_settings = system.settings["training"]

    model = TetherModel(
        number_of_states=system.number_of_states(),
        number_of_inputs=system.number_of_inputs(),
        width=int(model_settings["width"]),
        layers=int(model_settings["layers"]),
        hidden_width=int(model_settings["hidden_width"]),
        state_clamp=float(training_settings["state_clamp"]),
    )
    return model


def save_model(path, model, system, normaliser):
    """
    Save a trained model together with everything needed to use it later.

    Parameters
    ----------
    path : Path
        For example results/van_der_pol/training/<run>/model.pt
    model : TetherModel
    system : System
    normaliser : Normaliser

    The file holds: the weights, the model sizes, the normalisation numbers, the state and input names,
    and the full config.yaml that was used.
    """
    saved = {}
    saved["weights"] = model.state_dict()
    saved["sizes"] = {
        "number_of_states": model.number_of_states,
        "number_of_inputs": model.number_of_inputs,
        "width": int(system.settings["model"]["width"]),
        "layers": int(system.settings["model"]["layers"]),
        "hidden_width": int(system.settings["model"]["hidden_width"]),
        "state_clamp": model.state_clamp,
    }
    saved["normaliser"] = normaliser.to_dictionary()
    saved["state_names"] = list(system.state_names)
    saved["input_names"] = list(system.input_names)
    saved["system_name"] = system.name
    saved["config"] = system.settings
    torch.save(saved, path)


def load_model(path, device):
    """
    Load a model saved by save_model().

    Parameters
    ----------
    path : str or Path
        The model.pt file.
    device : torch.device

    Returns
    -------
    model : TetherModel  (in evaluation mode, on `device`)
    saved : dict         everything else that was saved (normaliser numbers, names, config)

    Example
    -------
        model, saved = load_model("results/van_der_pol/training/2026-12-02_15-01/model.pt",
                                  torch.device("cpu"))
    """
    saved = torch.load(path, map_location=device, weights_only=False)
    sizes = saved["sizes"]

    model = TetherModel(
        number_of_states=sizes["number_of_states"],
        number_of_inputs=sizes["number_of_inputs"],
        width=sizes["width"],
        layers=sizes["layers"],
        hidden_width=sizes["hidden_width"],
        state_clamp=sizes["state_clamp"],
    )
    model.load_state_dict(saved["weights"])
    model.to(device)
    model.eval()

    return model, saved
