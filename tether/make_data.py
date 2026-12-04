"""
Make all the training data automatically from your equation.

What happens, in order:
    1. Build an input signal for each input (see input_signals.py: multisine, step and hold, binary
       switching, chirp, random each step, or your own custom function).
    2. Pick a random starting state inside data.start_range.
    3. Simulate the true system, pushed by that input, one time step at a time
       (one of five methods, see simulation_methods.py and the `simulation` block of config.yaml).
    4. Do this three times: one long trajectory for training, one for validation, one for testing.
    5. Compute the normalisation numbers (average and spread of every variable) from the TRAINING
       trajectory only, so the model sees numbers of about size 1.
    6. Cut the long trajectories into short overlapping pieces called "windows".

Words used in this file
-----------------------
    trajectory   one long simulated run:  states [steps + 1, number_of_states],  inputs [steps, number_of_inputs]
    window       a short piece of a trajectory: context_steps + horizon steps long
    normalised   shifted and scaled:  (value - average) / spread   -> numbers of about size 1

Reproducibility: everything here depends only on data.data_seed, so every training seed sees exactly the
same data. The order of the random draws is: the input signal of each input first, then the starting state;
training, then validation, then test. Keep this order: it makes data from earlier experiments reproducible.
"""

import copy

import numpy as np
import torch

from tether.console import progress_bar
from tether.input_signals import make_inputs
from tether.simulation_methods import SIMULATION_METHODS, one_small_step


# ==========================================================================================================
# 1. Simulating the true system
# ==========================================================================================================
def read_simulation_settings(system, method=None):
    """
    How the true system is simulated, from the `simulation` block of config.yaml.

    The block is optional. Without it: forward Euler, one step per time step, no lower limits.

        simulation:
          method: runge_kutta_4       # euler | midpoint | heun | runge_kutta_3 | runge_kutta_4
          substeps: 10                # small steps inside one time step
          lower_limits:               # optional: a state never goes below this (for example a quantity >= 0)
            some_state: 0.0

    Parameters
    ----------
    system : System
    method : str or None
        A simulation method that replaces the one in config.yaml (from --simulation-method).
        None = the method in config.yaml.

    Returns
    -------
    dict with
        "method"        one of SIMULATION_METHODS (see simulation_methods.py)
        "substeps"      int
        "lower_limits"  list (one entry per state, None = no limit for that state)

    Example
    -------
        simulation = read_simulation_settings(system)
        print(simulation["method"])     # "euler" when config.yaml has no simulation block

        simulation = read_simulation_settings(system, method="heun")
        print(simulation["method"])     # "heun", whatever config.yaml says
    """
    block = system.settings.get("simulation")
    if block is None:
        block = {}

    # Step 1: method (the command-line one wins) and number of small steps
    if method is None:
        method = str(block.get("method", "euler"))
    else:
        method = str(method)

    if method not in SIMULATION_METHODS:
        raise ValueError(f"\n\nPROBLEM: simulation method '{method}' is unknown. Choose one of {SIMULATION_METHODS}.\n")

    substeps = int(block.get("substeps", 1))

    # Step 2: one lower limit per state (None where there is no limit)
    limits_block = block.get("lower_limits")
    if limits_block is None:
        limits_block = {}

    lower_limits = []
    for name in system.state_names:
        if name in limits_block:
            lower_limits.append(float(limits_block[name]))
        else:
            lower_limits.append(None)

    settings = {}
    settings["method"] = method
    settings["substeps"] = substeps
    settings["lower_limits"] = lower_limits
    return settings


def apply_lower_limits(state, lower_limits):
    """
    Keep every state at or above its lower limit (NumPy). States without a limit are not changed.

    Parameters
    ----------
    state : NumPy array [number_of_states]
    lower_limits : list (None = no limit)

    Returns
    -------
    NumPy array [number_of_states]
    """
    limited = state.copy()
    for i in range(len(lower_limits)):
        if lower_limits[i] is not None:
            limited[i] = np.maximum(limited[i], lower_limits[i])
    return limited


def rates_of_change(equation, state, control):
    """
    Call the user's equation and return the rates of change as a NumPy array.

    Parameters
    ----------
    equation : function
    state : NumPy array [number_of_states]
    control : list of float

    Returns
    -------
    NumPy array [number_of_states]
    """
    rates = equation(state, control)
    return np.array(rates, dtype=float)


def simulate_one_step(equation, state, control, time_step, simulation=None):
    """
    Move the true system forward by ONE time step.

    The control input is held constant during the whole time step. The time step is split into
    `substeps` small steps of size h = time_step / substeps. One small step uses the chosen method
    (euler, midpoint, heun, runge_kutta_3 or runge_kutta_4; the formulas are in simulation_methods.py).
    For example, forward Euler is   next = state + h x rate(state).

    After every small step the lower limits are applied (if any).

    Parameters
    ----------
    equation : function
        The user's equation(state, control), returning one rate of change per state.
    state : NumPy array, shape [number_of_states]
        The current state.
    control : list of float, length number_of_inputs
        The control input applied during this step.
    time_step : float
        Seconds between two steps.
    simulation : dict or None
        From read_simulation_settings(). None = forward Euler, one step, no limits.

    Returns
    -------
    NumPy array, shape [number_of_states]
        The next state.

    Example
    -------
        next_state = simulate_one_step(equation, np.array([1.0, 0.0]), [0.0], 0.1)
    """
    if simulation is None:
        simulation = {"method": "euler", "substeps": 1, "lower_limits": [None] * len(state)}

    substeps = simulation["substeps"]
    small_step = time_step / substeps
    method = simulation["method"]
    current = state

    # The rate of change for a given state, with this step's control input held fixed
    def rate(some_state):
        return rates_of_change(equation, some_state, control)

    for _ in range(substeps):
        # one small step with the chosen method (simulation_methods.py)
        current = one_small_step(method, rate, current, small_step)

        # keep every state above its lower limit
        if any(limit is not None for limit in simulation["lower_limits"]):
            current = apply_lower_limits(current, simulation["lower_limits"])

    return current


def simulate_trajectory(equation, start_state, inputs, time_step, simulation=None):
    """
    Simulate the true system for many steps.

    Parameters
    ----------
    equation : function
        The user's equation(state, control).
    start_state : NumPy array, shape [number_of_states]
        Where the system starts.
    inputs : NumPy array, shape [steps, number_of_inputs]
        The control input for every step.
    time_step : float
        Seconds between two steps.
    simulation : dict or None
        From read_simulation_settings().

    Returns
    -------
    NumPy array, shape [steps + 1, number_of_states]
        Row 0 is the start, row k is the state after k steps.

    Example
    -------
        states = simulate_trajectory(equation, np.array([1.0, 0.0]), np.zeros((100, 1)), 0.1)
        print(states.shape)    # (101, 2)
    """
    number_of_steps = inputs.shape[0]
    number_of_states = len(start_state)

    # Step 1: an empty table, then put the start in row 0
    states = np.empty((number_of_steps + 1, number_of_states))
    states[0] = start_state

    # Step 2: one step at a time
    for k in range(number_of_steps):
        # 2a: the control input for this step, as a plain list
        control = []
        for j in range(inputs.shape[1]):
            control.append(inputs[k, j])

        # 2b: move one step
        states[k + 1] = simulate_one_step(equation, states[k], control, time_step, simulation)

        # 2c: stop with a clear message if the simulation blew up
        all_finite = np.all(np.isfinite(states[k + 1]))
        largest = np.max(np.abs(states[k + 1]))
        if (not all_finite) or largest > 1e6:
            raise FloatingPointError(
                f"The simulation blew up at step {k + 1}. Make data.input_amplitude or data.time_step "
                f"smaller in config.yaml.")

    return states


def resimulate_with_method(system, states, inputs, method):
    """
    Simulate an existing trajectory AGAIN with another simulation method: the same starting state and the
    same inputs, only the stepping method changes (substeps and lower limits stay as in config.yaml).

    Used by --task predict --simulation-method ..., to test a trained model on data made by a different
    simulator than the one it was trained on.

    Parameters
    ----------
    system : System
    states : NumPy array [steps + 1, number_of_states]   (only row 0, the start, is used)
    inputs : NumPy array [steps, number_of_inputs]
    method : str   one of SIMULATION_METHODS

    Returns
    -------
    NumPy array [steps + 1, number_of_states]

    Example
    -------
        new_states = resimulate_with_method(system, states, inputs, "heun")
    """
    simulation = read_simulation_settings(system, method=method)
    start_state = states[0]
    new_states = simulate_trajectory(system.equation, start_state, inputs, system.time_step, simulation)
    return new_states


# ==========================================================================================================
# 2. One long trajectory (the input signals themselves are in input_signals.py)
# ==========================================================================================================
def make_one_trajectory(system, number_of_steps, rng):
    """
    Make ONE long simulated trajectory.

    Order of random draws (keep it like this): the inputs first, then the starting state.

    Parameters
    ----------
    system : System
    number_of_steps : int
    rng : numpy.random.Generator

    Returns
    -------
    states : NumPy array [number_of_steps + 1, number_of_states]
    inputs : NumPy array [number_of_steps, number_of_inputs]
    """
    # Step 1: the control input
    inputs = make_inputs(system, number_of_steps, rng)

    # Step 2: a random starting state inside the start range
    low = []
    high = []
    for name in system.state_names:
        low.append(float(system.settings["data"]["start_range"][name][0]))
        high.append(float(system.settings["data"]["start_range"][name][1]))
    start_state = rng.uniform(low, high)

    # Step 3: simulate
    simulation = read_simulation_settings(system)
    states = simulate_trajectory(system.equation, start_state, inputs, system.time_step, simulation)

    return states, inputs


# ==========================================================================================================
# 3. Normalisation
# ==========================================================================================================
class Normaliser:
    """
    Shifts and scales states and inputs to about mean 0 and spread 1 (and back).

    The numbers come from the TRAINING trajectory only.

    Attributes
    ----------
    state_mean, state_spread : NumPy arrays [number_of_states]
    input_mean, input_spread : NumPy arrays [number_of_inputs]

    Example
    -------
        normaliser = Normaliser(state_mean, state_spread, input_mean, input_spread)
        small = normaliser.normalise_states(states)
        back = normaliser.physical_states(small)       # the same as `states` again
    """

    def __init__(self, state_mean, state_spread, input_mean, input_spread):
        self.state_mean = np.array(state_mean, dtype=float)
        self.state_spread = np.array(state_spread, dtype=float)
        self.input_mean = np.array(input_mean, dtype=float)
        self.input_spread = np.array(input_spread, dtype=float)

    def normalise_states(self, states):
        """Physical units -> normalised units (NumPy)."""
        return (states - self.state_mean) / self.state_spread

    def normalise_inputs(self, inputs):
        """Physical units -> normalised units (NumPy)."""
        return (inputs - self.input_mean) / self.input_spread

    def physical_states(self, normalised_states):
        """
        Normalised units -> physical units. Works for NumPy arrays and PyTorch tensors.

        For a tensor, the mean and spread are first turned into tensors of the same type
        (32-bit numbers on the same device), exactly like the earlier code.
        """
        if isinstance(normalised_states, torch.Tensor):
            mean = torch.as_tensor(self.state_mean, dtype=normalised_states.dtype,
                                   device=normalised_states.device)
            spread = torch.as_tensor(self.state_spread, dtype=normalised_states.dtype,
                                     device=normalised_states.device)
            return normalised_states * spread + mean

        return normalised_states * self.state_spread + self.state_mean

    def to_dictionary(self):
        """The four lists of numbers, ready to be saved in a file."""
        result = {}
        result["state_mean"] = self.state_mean.tolist()
        result["state_spread"] = self.state_spread.tolist()
        result["input_mean"] = self.input_mean.tolist()
        result["input_spread"] = self.input_spread.tolist()
        return result


def normaliser_from_dictionary(numbers):
    """
    Rebuild a Normaliser from the dictionary saved by Normaliser.to_dictionary().

    Parameters
    ----------
    numbers : dict
        With keys state_mean, state_spread, input_mean, input_spread.

    Returns
    -------
    Normaliser
    """
    return Normaliser(numbers["state_mean"], numbers["state_spread"],
                      numbers["input_mean"], numbers["input_spread"])


# ==========================================================================================================
# 4. Windows
# ==========================================================================================================
def cut_windows(states, inputs, normaliser, length, stride, max_windows, rng):
    """
    Cut one long trajectory into many short, overlapping, normalised windows.

    One window = length + 1 states and length inputs.
    Window starts are 0, stride, 2 x stride, ...

    Parameters
    ----------
    states : NumPy array [steps + 1, number_of_states]   physical units
    inputs : NumPy array [steps, number_of_inputs]         physical units
    normaliser : Normaliser
    length : int
        Steps per window (context_steps + horizon).
    stride : int
        Gap between two window starts.
    max_windows : int or None
        Keep at most this many windows (a random choice, in time order). None = keep all.
    rng : numpy.random.Generator
        Only used when there are more windows than max_windows.

    Returns
    -------
    state_windows : tensor [number_of_windows, length + 1, number_of_states]   normalised, 32-bit
    input_windows : tensor [number_of_windows, length, number_of_inputs]         normalised, 32-bit

    Example
    -------
        state_windows, input_windows = cut_windows(states, inputs, normaliser, 60, 5, None, rng)
    """
    # Step 1: every possible window start (the last window must still fit)
    last_possible_start = len(inputs) - length
    starts = np.arange(0, last_possible_start + 1, stride)

    # Step 2: too many windows? keep a random subset, in time order
    if max_windows is not None:
        if len(starts) > max_windows:
            chosen = rng.choice(starts, size=max_windows, replace=False)
            starts = np.sort(chosen)

    # Step 3: normalise the whole trajectory once
    states_normalised = normaliser.normalise_states(states)
    inputs_normalised = normaliser.normalise_inputs(inputs)

    # Step 4: cut out each window
    state_pieces = []
    input_pieces = []
    for start in starts:
        state_pieces.append(states_normalised[start:start + length + 1])
        input_pieces.append(inputs_normalised[start:start + length])

    # Step 5: stack them and turn them into 32-bit PyTorch tensors
    state_windows = torch.tensor(np.stack(state_pieces), dtype=torch.float32)
    input_windows = torch.tensor(np.stack(input_pieces), dtype=torch.float32)

    return state_windows, input_windows


# ==========================================================================================================
# 5. Everything together
# ==========================================================================================================
def build_dataset(system, quick=False, show_progress=False):
    """
    Make the training, validation and test data for one system.

    Parameters
    ----------
    system : System
        From load_system().
    quick : bool
        True = code check only: keep very few windows so it finishes in seconds.
    show_progress : bool
        True = show a progress bar while the three trajectories are simulated.

    Returns
    -------
    dict with
        "trajectories"      {"train": (states, inputs), "validation": (...), "test": (...)}  physical units
        "normaliser"        Normaliser (from the training trajectory)
        "train_states", "train_inputs"              training windows (tensors)
        "validation_states", "validation_inputs"    validation windows (tensors)
        "increment_spread"  typical size of one true step-to-step change, normalised units (one per state)

    Example
    -------
        dataset = build_dataset(system)
        print(dataset["train_states"].shape)     # [windows, context_steps + horizon_final + 1, states]
    """
    data_settings = system.settings["data"]
    training_settings = system.settings["training"]

    # Step 1: one random generator for all three trajectories
    data_seed = int(data_settings["data_seed"])
    rng = np.random.default_rng(data_seed)

    # Step 2: three long trajectories, in this order (they share the generator)
    step_counts = {}
    step_counts["train"] = int(data_settings["training_steps"])
    step_counts["validation"] = int(data_settings["validation_steps"])
    step_counts["test"] = int(data_settings["test_steps"])

    if show_progress:
        bar = progress_bar(3, "Making data", "trajectory")

    trajectories = {}
    for part in ["train", "validation", "test"]:
        states, inputs = make_one_trajectory(system, step_counts[part], rng)
        trajectories[part] = (states, inputs)
        if show_progress:
            bar.update(1)

    if show_progress:
        bar.close()

    # Step 3: normalisation numbers from the TRAINING trajectory only
    train_states, train_inputs = trajectories["train"]
    normaliser = Normaliser(
        state_mean=np.mean(train_states, axis=0),
        state_spread=np.std(train_states, axis=0),
        input_mean=np.mean(train_inputs, axis=0),
        input_spread=np.std(train_inputs, axis=0),
    )

    # Step 4: window size: context steps + the longest training horizon
    context_steps = int(training_settings["context_steps"])
    horizon_final = int(training_settings["horizon_final"])
    window_length = context_steps + horizon_final
    stride = int(training_settings["window_stride"])

    # Step 5: quick mode keeps only a few windows
    if quick:
        max_train_windows = 512
        max_validation_windows = 128
    else:
        max_train_windows = None
        max_validation_windows = None

    # Step 6: a SEPARATE generator for choosing windows, so it never changes the trajectories
    window_rng = np.random.default_rng(data_seed + 1)

    train_state_windows, train_input_windows = cut_windows(
        train_states, train_inputs, normaliser, window_length, stride, max_train_windows, window_rng)

    validation_states, validation_inputs = trajectories["validation"]
    validation_state_windows, validation_input_windows = cut_windows(
        validation_states, validation_inputs, normaliser, window_length, stride, max_validation_windows,
        window_rng)

    # Step 7: typical size of one true step-to-step change (normalised, training trajectory)
    # The model multiplies its output by this, so its raw output has size about 1.
    train_states_normalised = normaliser.normalise_states(train_states)
    one_step_changes = np.diff(train_states_normalised, axis=0)
    increment_spread = np.std(one_step_changes, axis=0)

    # Step 8: collect everything
    dataset = {}
    dataset["trajectories"] = trajectories
    dataset["normaliser"] = normaliser
    dataset["train_states"] = train_state_windows
    dataset["train_inputs"] = train_input_windows
    dataset["validation_states"] = validation_state_windows
    dataset["validation_inputs"] = validation_input_windows
    dataset["increment_spread"] = increment_spread

    return dataset


# ==========================================================================================================
# 6. A brand-new test trajectory (for --task predict)
# ==========================================================================================================
def make_new_test_trajectory(system, new_test_settings):
    """
    Make ONE brand-new test trajectory that the model has never seen, with its own seed.

    Optionally with WIDER (or narrower) ranges than in training, to see how far Tether stretches beyond
    what it learned. The training settings themselves are never changed.

    Parameters
    ----------
    system : System
        With the settings the model was trained with.
    new_test_settings : dict
        The prediction.new_test_data block of config.yaml:
            seed             (required) the random seed for this trajectory
            steps            (optional) its length; default = data.test_steps
            start_range      (optional) new start ranges, one per state; default = the training ranges
            input_amplitude  (optional) new input amplitudes, one per input; default = the training ones
            input_signal     (optional) another input signal type, for example chirp; default = the training one
                             (set from the command line with --input-signal)

    Returns
    -------
    states : NumPy array [steps + 1, number_of_states]
    inputs : NumPy array [steps, number_of_inputs]

    Example
    -------
        states, inputs = make_new_test_trajectory(system, {"seed": 777})
    """
    # Step 1: a COPY of the system whose data settings we may change (the original stays untouched)
    test_system = copy.copy(system)
    test_system.settings = copy.deepcopy(system.settings)
    data_settings = test_system.settings["data"]

    # Step 2: the optional new ranges
    if new_test_settings.get("start_range") is not None:
        data_settings["start_range"] = new_test_settings["start_range"]
    if new_test_settings.get("input_amplitude") is not None:
        data_settings["input_amplitude"] = new_test_settings["input_amplitude"]

    # Step 2b: the optional other input signal type (its knobs: from the data.input_signal block, or defaults)
    if new_test_settings.get("input_signal") is not None:
        data_settings["input_signal"]["type"] = str(new_test_settings["input_signal"])

    # Step 3: the length
    if new_test_settings.get("steps") is not None:
        number_of_steps = int(new_test_settings["steps"])
    else:
        number_of_steps = int(data_settings["test_steps"])

    # Step 4: a separate random generator with the new seed -> a trajectory never seen before
    rng = np.random.default_rng(int(new_test_settings["seed"]))
    states, inputs = make_one_trajectory(test_system, number_of_steps, rng)

    return states, inputs


def describe_test_data(system, new_test_settings):
    """
    One line of text that says which test data was used (for the summary).

    Parameters
    ----------
    system : System
        With the settings the model was trained with.
    new_test_settings : dict or None
        The prediction.new_test_data block, or None for the usual test trajectory.

    Returns
    -------
    str

    Example
    -------
        "Test data: NEW trajectory, seed 777, input signal chirp (training: multisine)"
    """
    data_settings = system.settings["data"]

    # Step 1: the usual test trajectory
    if new_test_settings is None:
        return f"Test data: the usual test trajectory (data seed {data_settings['data_seed']})"

    # Step 2: a new trajectory: its seed, and its ranges if they differ from training
    pieces = [f"Test data: NEW trajectory, seed {new_test_settings['seed']}"]

    new_starts = new_test_settings.get("start_range")
    if new_starts is not None and new_starts != data_settings["start_range"]:
        start_texts = []
        for name in system.state_names:
            start_texts.append(f"{name} {list(new_starts[name])}")
        pieces.append("start range " + ", ".join(start_texts) + " (training: different)")

    new_amplitudes = new_test_settings.get("input_amplitude")
    if new_amplitudes is not None and new_amplitudes != data_settings["input_amplitude"]:
        amplitude_texts = []
        for name in system.input_names:
            amplitude_texts.append(f"{name} ±{new_amplitudes[name]}")
        pieces.append("input amplitude " + ", ".join(amplitude_texts) + " (training: different)")

    training_signal = data_settings["input_signal"].get("type", "multisine")
    new_signal = new_test_settings.get("input_signal")
    if new_signal is not None and new_signal != training_signal:
        pieces.append(f"input signal {new_signal} (training: {training_signal})")

    return ", ".join(pieces)
