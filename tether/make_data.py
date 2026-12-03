"""
Make all the training data automatically from your equation.

What happens, in order:
    1. Build a control input for each input: either a "multisine" (many sine waves added together)
       or a "step and hold" signal (a random level, held for a random time, then a new level ...).
    2. Pick a random starting state inside data.start_range.
    3. Simulate the true system, pushed by that input, one time step at a time
       (forward Euler or fourth-order Runge-Kutta, see the `simulation` block of config.yaml).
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
same data. The order of the random draws is the same as in the earlier experiments (the input signal of
each input first, then the starting state; training, then validation, then test), so the Van der Pol and
four-tank data are identical to the data behind the earlier results.
"""

import copy

import numpy as np
import torch

from tether.console import progress_bar


# ==========================================================================================================
# 1. Simulating the true system
# ==========================================================================================================
def read_simulation_settings(system):
    """
    How the true system is simulated, from the `simulation` block of config.yaml.

    The block is optional. Without it: forward Euler, one step per time step, no lower limits
    (this is what Van der Pol uses).

        simulation:
          method: runge_kutta_4       # euler or runge_kutta_4
          substeps: 10                # small steps inside one time step
          lower_limits:               # optional: a state never goes below this (for example a water level >= 0)
            level_1: 0.0

    Parameters
    ----------
    system : System

    Returns
    -------
    dict with
        "method"        "euler" or "runge_kutta_4"
        "substeps"      int
        "lower_limits"  list (one entry per state, None = no limit for that state)

    Example
    -------
        simulation = read_simulation_settings(system)
        print(simulation["method"])     # "euler" for Van der Pol
    """
    block = system.settings.get("simulation")
    if block is None:
        block = {}

    # Step 1: method and number of small steps
    method = str(block.get("method", "euler"))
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
    `substeps` small steps of size h = time_step / substeps. One small step is:

        forward Euler:      next = state + h x rate(state)

        Runge-Kutta 4:      k1 = rate(state)
                            k2 = rate(state + h/2 x k1)
                            k3 = rate(state + h/2 x k2)
                            k4 = rate(state + h x k3)
                            next = state + h/6 x (k1 + 2 k2 + 2 k3 + k4)
                            (more accurate: it looks at the slope four times per small step)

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
    current = state

    for _ in range(substeps):
        if simulation["method"] == "runge_kutta_4":
            # the four slopes
            k1 = rates_of_change(equation, current, control)
            k2 = rates_of_change(equation, current + 0.5 * small_step * k1, control)
            k3 = rates_of_change(equation, current + 0.5 * small_step * k2, control)
            k4 = rates_of_change(equation, current + small_step * k3, control)

            # their weighted average
            weighted_sum = k1 + 2 * k2 + 2 * k3 + k4
            current = current + small_step / 6.0 * weighted_sum
        else:
            # forward Euler
            rates = rates_of_change(equation, current, control)
            current = current + small_step * rates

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


# ==========================================================================================================
# 2. The wiggly control input (multisine)
# ==========================================================================================================
def multisine(number_of_steps, time_step, lowest_frequency, highest_frequency, number_of_waves, amplitude,
              rng, spacing="linear"):
    """
    Build one control input signal by adding several sine waves together.

    Parameters
    ----------
    number_of_steps : int
        Length of the signal.
    time_step : float
        Seconds between two steps.
    lowest_frequency, highest_frequency : float
        Frequencies (hertz) of the slowest and the fastest wave.
    number_of_waves : int
        How many sine waves are added together.
    amplitude : float
        The largest size the final signal reaches (it swings between -amplitude and +amplitude).
    rng : numpy.random.Generator
        Seeded random generator (gives every wave a random starting angle).
    spacing : str
        "linear" = equal gaps between the frequencies, "log" = equal ratios.

    Returns
    -------
    NumPy array, shape [number_of_steps]

    Example
    -------
        rng = np.random.default_rng(0)
        signal = multisine(1000, 0.1, 0.005, 4.88, 30, 15.0, rng)
        print(np.max(np.abs(signal)))     # 15.0
    """
    # Step 1: the time points 0, dt, 2 dt, ...
    step_numbers = np.arange(number_of_steps)
    times = step_numbers * time_step

    # Step 2: the frequency of each wave
    if spacing == "linear":
        frequencies = np.linspace(lowest_frequency, highest_frequency, number_of_waves)
    elif spacing == "log":
        frequencies = np.geomspace(lowest_frequency, highest_frequency, number_of_waves)
    else:
        raise ValueError(f"Unknown spacing '{spacing}'. Use 'linear' or 'log'.")

    # Step 3: a random starting angle for each wave (all drawn at once: keeps the earlier data identical)
    phases = rng.uniform(0.0, 2.0 * np.pi, number_of_waves)

    # Step 4: make each wave
    all_waves = []
    for i in range(number_of_waves):
        angle = 2.0 * np.pi * frequencies[i] * times + phases[i]
        one_wave = np.sin(angle)
        all_waves.append(one_wave)

    # Step 5: add the waves together, row by row
    # (np.sum over a table adds in the same order as the earlier code, so the numbers are bit-for-bit equal)
    wave_table = np.stack(all_waves, axis=1)
    signal = np.sum(wave_table, axis=1)

    # Step 6: rescale so the largest size is exactly `amplitude`
    largest_value = np.max(np.abs(signal))
    signal = signal / largest_value
    signal = signal * amplitude

    return signal


def step_and_hold(number_of_steps, low, high, hold_min, hold_max, rng):
    """
    Build one "step and hold" input signal: pick a random level, hold it for a random number of steps,
    then pick a new level, and so on (like a pump that is switched to a new flow now and then).

    Parameters
    ----------
    number_of_steps : int
        Length of the signal.
    low, high : float
        Every level is drawn evenly between low and high.
    hold_min, hold_max : int
        Every level is held for between hold_min and hold_max steps (both included).
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array, shape [number_of_steps]

    Example
    -------
        rng = np.random.default_rng(0)
        signal = step_and_hold(1000, 0.0, 4.0, 10, 60, rng)
    """
    signal = np.empty(number_of_steps)

    step = 0
    while step < number_of_steps:
        # Step 1: how long this level is held (keep this draw BEFORE the level: same order as the earlier code)
        hold = int(rng.integers(hold_min, hold_max + 1))

        # Step 2: the level
        level = rng.uniform(low, high)

        # Step 3: fill it in (the last piece may be cut short at the end of the signal)
        signal[step:step + hold] = level
        step = step + hold

    return signal


def make_inputs(system, number_of_steps, rng):
    """
    Build the control input for every input of the system, one input after another.

    data.input_signal.type decides the kind of signal:
        multisine       input = input_centre + multisine that swings by input_amplitude
        step_and_hold   input = random levels between input_centre - input_amplitude and
                                input_centre + input_amplitude, each held for hold_min .. hold_max steps

    Parameters
    ----------
    system : System
        From load_system().
    number_of_steps : int
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array, shape [number_of_steps, number_of_inputs]
    """
    data_settings = system.settings["data"]
    signal_settings = data_settings["input_signal"]
    signal_type = signal_settings.get("type", "multisine")

    columns = []
    for name in system.input_names:
        # Step 1: the settings for this input
        centre = float(data_settings["input_centre"][name])
        amplitude = float(data_settings["input_amplitude"][name])

        if signal_type == "step_and_hold":
            # Step 2a: random levels between centre - amplitude and centre + amplitude
            low = centre - amplitude
            high = centre + amplitude
            one_input = step_and_hold(
                number_of_steps,
                low,
                high,
                int(signal_settings["hold_min"]),
                int(signal_settings["hold_max"]),
                rng,
            )
        else:
            # Step 2b: the wiggly multisine, moved to its centre
            wiggle = multisine(
                number_of_steps,
                system.time_step,
                float(signal_settings["lowest_frequency"]),
                float(signal_settings["highest_frequency"]),
                int(signal_settings["number_of_waves"]),
                amplitude,
                rng,
                signal_settings.get("spacing", "linear"),
            )
            one_input = centre + wiggle

        columns.append(one_input)

    # Step 3: one column per input
    inputs = np.stack(columns, axis=1)
    return inputs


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
        print(dataset["train_states"].shape)     # (7989, 61, 2) for Van der Pol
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
        "Test data: NEW trajectory, seed 777, start range position [-3.5, 3.5], velocity [-2.0, 2.0]"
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

    return ", ".join(pieces)
