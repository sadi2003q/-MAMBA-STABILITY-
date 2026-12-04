"""
Input signals: the made-up control inputs used to CREATE THE TRAINING DATA.

(Not to be confused with the controller in model predictive control, which decides the input at run time.)

A good input signal pushes the system around enough that the data shows how it really behaves.
Pick one in config.yaml (or with --input-signal on the command line):

    data:
      input_signal:
        type: multisine            # one of the six types below

    type               what it looks like                                        good for
    ----------------   -------------------------------------------------------   ----------------------------------
    multisine          many sine waves added together                            fast, smooth systems
    step_and_hold      a random level, held for a while, then a jump             slow or switched systems
    binary_switching   jumps between ONLY the lowest and the highest value       a quick wide-range test signal
    chirp              one sine wave that gets steadily faster, again and again  slow-to-fast behaviour
    random_each_step   a new random value at every single step                   rough, noise-like excitation
    custom             your own function make_input_signal(...) in equation.py   anything else

Every built-in type stays between  input_centre - input_amplitude  and  input_centre + input_amplitude.
Each type has its own small block of knobs (all optional; the defaults are listed in DEFAULT_KNOBS below):

    data:
      input_signal:
        type: chirp
        chirp:
          start_frequency: 0.01
          end_frequency: 2.0
          sweep_steps: 1000

The custom function
-------------------
Write it in the system's equation.py:

    def make_input_signal(number_of_steps, time_step, rng):
        # use rng for EVERY random draw (so the data is fixed by data_seed)
        # return a NumPy array of shape [number_of_steps, number_of_inputs]
        ...

and choose it with  type: custom  (another function name can be given with  custom: {function: my_name}).
"""

import numpy as np

SIGNAL_TYPES = ["multisine", "step_and_hold", "binary_switching", "chirp", "random_each_step", "custom"]


def default_knobs(signal_type, time_step):
    """
    The default knobs of one signal type. Some depend on the time step (faster sampling -> faster signals).

    Parameters
    ----------
    signal_type : str
    time_step : float

    Returns
    -------
    dict

    Example
    -------
        default_knobs("step_and_hold", 5.0)    # {"hold_min": 10, "hold_max": 60}
    """
    # the fastest wave a sampled signal can show is 0.5 / time_step (the Nyquist frequency)
    fastest = 0.49 / time_step

    if signal_type == "multisine":
        return {"lowest_frequency": 0.001 / time_step, "highest_frequency": fastest,
                "number_of_waves": 30, "spacing": "linear"}
    if signal_type == "step_and_hold":
        return {"hold_min": 10, "hold_max": 60}
    if signal_type == "binary_switching":
        return {"hold_min": 10, "hold_max": 60}
    if signal_type == "chirp":
        return {"start_frequency": 0.002 / time_step, "end_frequency": 0.4 / time_step, "sweep_steps": 1000}
    if signal_type == "random_each_step":
        return {}
    if signal_type == "custom":
        return {"function": "make_input_signal"}

    raise ValueError(f"Unknown input signal type '{signal_type}'. Choose one of {SIGNAL_TYPES}.")


def read_knobs(signal_settings, signal_type, time_step):
    """
    The knobs for one signal type: the defaults, replaced by whatever config.yaml gives.

    Two layouts are understood:
        new layout:   input_signal: {type: multisine, multisine: {lowest_frequency: ...}}
        old layout:   input_signal: {type: multisine, lowest_frequency: ...}     (models trained before v1.0)

    Parameters
    ----------
    signal_settings : dict
        The data.input_signal block of config.yaml.
    signal_type : str
    time_step : float

    Returns
    -------
    dict
    """
    # Step 1: start from the defaults
    knobs = default_knobs(signal_type, time_step)

    # Step 2: the type's own block (new layout), or the input_signal block itself (old layout)
    own_block = signal_settings.get(signal_type)
    if isinstance(own_block, dict):
        source = own_block
    else:
        source = signal_settings

    # Step 3: replace every default that the config gives
    for key in knobs:
        if key in source:
            knobs[key] = source[key]

    return knobs


# ==========================================================================================================
# The five built-in signals (each makes ONE input; make_inputs() puts them side by side)
# ==========================================================================================================
def multisine(number_of_steps, time_step, lowest_frequency, highest_frequency, number_of_waves, amplitude,
              rng, spacing="linear"):
    """
    Several sine waves added together, rescaled so the largest size is exactly `amplitude`.

    Parameters
    ----------
    number_of_steps : int
    time_step : float
    lowest_frequency, highest_frequency : float
        Frequencies (hertz) of the slowest and the fastest wave.
    number_of_waves : int
    amplitude : float
        The signal swings between -amplitude and +amplitude.
    rng : numpy.random.Generator
        Gives every wave a random starting angle.
    spacing : str
        "linear" = equal gaps between the frequencies, "log" = equal ratios.

    Returns
    -------
    NumPy array [number_of_steps]

    Example
    -------
        signal = multisine(1000, 0.1, 0.005, 4.88, 30, 15.0, np.random.default_rng(0))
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

    # Step 3: a random starting angle for each wave (all drawn at once: keeps earlier data identical)
    phases = rng.uniform(0.0, 2.0 * np.pi, number_of_waves)

    # Step 4: make each wave
    all_waves = []
    for i in range(number_of_waves):
        angle = 2.0 * np.pi * frequencies[i] * times + phases[i]
        one_wave = np.sin(angle)
        all_waves.append(one_wave)

    # Step 5: add the waves together, row by row (same adding order as the earlier code: bit-for-bit equal)
    wave_table = np.stack(all_waves, axis=1)
    signal = np.sum(wave_table, axis=1)

    # Step 6: rescale so the largest size is exactly `amplitude`
    largest_value = np.max(np.abs(signal))
    signal = signal / largest_value
    signal = signal * amplitude

    return signal


def step_and_hold(number_of_steps, low, high, hold_min, hold_max, rng):
    """
    A random level, held for a random number of steps, then a new random level, and so on.

    Parameters
    ----------
    number_of_steps : int
    low, high : float
        Every level is drawn evenly between low and high.
    hold_min, hold_max : int
        Every level is held for between hold_min and hold_max steps (both included).
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps]

    Example
    -------
        signal = step_and_hold(1000, 0.0, 4.0, 10, 60, np.random.default_rng(0))
    """
    signal = np.empty(number_of_steps)

    step = 0
    while step < number_of_steps:
        # Step 1: how long this level is held (this draw comes BEFORE the level: same order as earlier code)
        hold = int(rng.integers(hold_min, hold_max + 1))

        # Step 2: the level
        level = rng.uniform(low, high)

        # Step 3: fill it in (the last piece may be cut short at the end)
        signal[step:step + hold] = level
        step = step + hold

    return signal


def binary_switching(number_of_steps, low, high, hold_min, hold_max, rng):
    """
    Jumps between ONLY two values, the lowest and the highest, each held for a random number of steps.
    (Known in the literature as a pseudo-random binary signal.)

    Parameters
    ----------
    number_of_steps : int
    low, high : float
        The two values.
    hold_min, hold_max : int
        Each value is held for between hold_min and hold_max steps (both included).
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps]

    Example
    -------
        signal = binary_switching(1000, -1.0, 1.0, 5, 20, np.random.default_rng(0))
    """
    signal = np.empty(number_of_steps)

    # Step 1: start at the low or the high value, by a coin flip
    if rng.uniform(0.0, 1.0) < 0.5:
        value = low
    else:
        value = high

    step = 0
    while step < number_of_steps:
        # Step 2: how long this value is held
        hold = int(rng.integers(hold_min, hold_max + 1))

        # Step 3: fill it in
        signal[step:step + hold] = value
        step = step + hold

        # Step 4: switch to the other value
        if value == low:
            value = high
        else:
            value = low

    return signal


def chirp(number_of_steps, time_step, start_frequency, end_frequency, sweep_steps, amplitude, rng):
    """
    One sine wave whose frequency rises steadily from start_frequency to end_frequency over `sweep_steps`
    steps; then the sweep starts again (with a new random starting angle), until the signal is long enough.

    For one sweep of length T seconds, at time t inside the sweep:
        frequency(t) = start + (end - start) x t / T
        angle(t)     = 2 pi x (start x t + (end - start) x t^2 / (2 T)) + random starting angle

    Parameters
    ----------
    number_of_steps : int
    time_step : float
    start_frequency, end_frequency : float
        Hertz.
    sweep_steps : int
        Length of one sweep in steps.
    amplitude : float
        The signal swings between -amplitude and +amplitude.
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps]

    Example
    -------
        signal = chirp(5000, 0.1, 0.02, 4.0, 1000, 15.0, np.random.default_rng(0))
    """
    signal = np.empty(number_of_steps)
    sweep_seconds = sweep_steps * time_step

    step = 0
    while step < number_of_steps:
        # Step 1: a random starting angle for this sweep
        start_angle = rng.uniform(0.0, 2.0 * np.pi)

        # Step 2: the time points inside this sweep (the last sweep may be cut short)
        steps_in_this_sweep = min(sweep_steps, number_of_steps - step)
        times = np.arange(steps_in_this_sweep) * time_step

        # Step 3: the angle at every time point
        rising_part = (end_frequency - start_frequency) * times * times / (2.0 * sweep_seconds)
        angle = 2.0 * np.pi * (start_frequency * times + rising_part) + start_angle

        # Step 4: the sine wave, scaled to the amplitude
        signal[step:step + steps_in_this_sweep] = amplitude * np.sin(angle)
        step = step + steps_in_this_sweep

    return signal


def random_each_step(number_of_steps, low, high, rng):
    """
    A new random value at every single step, drawn evenly between low and high.

    Parameters
    ----------
    number_of_steps : int
    low, high : float
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps]

    Example
    -------
        signal = random_each_step(1000, -1.0, 1.0, np.random.default_rng(0))
    """
    signal = rng.uniform(low, high, number_of_steps)
    return signal


# ==========================================================================================================
# The custom signal
# ==========================================================================================================
def custom_signal(system, function_name, number_of_steps, rng):
    """
    Call the user's own input-signal function from equation.py and check what comes back.

    Parameters
    ----------
    system : System
    function_name : str
        The function's name in equation.py (default make_input_signal).
    number_of_steps : int
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps, number_of_inputs]
    """
    # Step 1: find the function in equation.py
    module = system.module
    if module is None or not hasattr(module, function_name):
        raise ValueError(
            f"\n\nPROBLEM IN YOUR SYSTEM FILES:\n  input_signal type is 'custom', but equation.py has no function "
            f"called '{function_name}'.\n  Add:  def {function_name}(number_of_steps, time_step, rng): ...\n")
    function = getattr(module, function_name)

    # Step 2: call it
    signal = function(number_of_steps, system.time_step, rng)
    signal = np.array(signal, dtype=float)

    # Step 3: a single input may come back as a flat list -> make it one column
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)

    # Step 4: check the shape and the values
    expected_shape = (number_of_steps, system.number_of_inputs())
    if signal.shape != expected_shape:
        raise ValueError(
            f"\n\nPROBLEM IN YOUR SYSTEM FILES:\n  {function_name}() returned shape {signal.shape}, but "
            f"{expected_shape} was expected (number_of_steps rows, one column per input {system.input_names}).\n")
    if not np.all(np.isfinite(signal)):
        raise ValueError(f"\n\nPROBLEM IN YOUR SYSTEM FILES:\n  {function_name}() returned missing or infinite values.\n")

    return signal


# ==========================================================================================================
# All inputs together
# ==========================================================================================================
def make_inputs(system, number_of_steps, rng):
    """
    Build the input signal for every input of the system.

    Built-in types: one input after another (each input gets its own random draws, in input order).
    Custom type: the user's function makes all inputs at once.

    Parameters
    ----------
    system : System
    number_of_steps : int
    rng : numpy.random.Generator

    Returns
    -------
    NumPy array [number_of_steps, number_of_inputs]

    Example
    -------
        inputs = make_inputs(system, 40000, np.random.default_rng(12345))
    """
    data_settings = system.settings["data"]
    signal_settings = data_settings["input_signal"]
    signal_type = signal_settings.get("type", "multisine")
    knobs = read_knobs(signal_settings, signal_type, system.time_step)

    # Custom: the user's function makes everything
    if signal_type == "custom":
        return custom_signal(system, str(knobs["function"]), number_of_steps, rng)

    columns = []
    for name in system.input_names:
        # Step 1: this input's centre and amplitude, and its lowest and highest value
        centre = float(data_settings["input_centre"][name])
        amplitude = float(data_settings["input_amplitude"][name])
        low = centre - amplitude
        high = centre + amplitude

        # Step 2: the chosen signal
        if signal_type == "multisine":
            wiggle = multisine(number_of_steps, system.time_step, float(knobs["lowest_frequency"]),
                               float(knobs["highest_frequency"]), int(knobs["number_of_waves"]), amplitude, rng,
                               str(knobs["spacing"]))
            one_input = centre + wiggle
        elif signal_type == "step_and_hold":
            one_input = step_and_hold(number_of_steps, low, high, int(knobs["hold_min"]), int(knobs["hold_max"]), rng)
        elif signal_type == "binary_switching":
            one_input = binary_switching(number_of_steps, low, high, int(knobs["hold_min"]), int(knobs["hold_max"]),
                                         rng)
        elif signal_type == "chirp":
            wiggle = chirp(number_of_steps, system.time_step, float(knobs["start_frequency"]),
                           float(knobs["end_frequency"]), int(knobs["sweep_steps"]), amplitude, rng)
            one_input = centre + wiggle
        elif signal_type == "random_each_step":
            one_input = random_each_step(number_of_steps, low, high, rng)
        else:
            raise ValueError(f"Unknown input signal type '{signal_type}'. Choose one of {SIGNAL_TYPES}.")

        columns.append(one_input)

    # Step 3: one column per input
    inputs = np.stack(columns, axis=1)
    return inputs
