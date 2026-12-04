"""
Read one system folder and check it.

A system folder (for example equations/my_system/) holds three files:

    equation.py    the physics: state names, input names and the equation function
    config.yaml    every knob for making data, the model, training and testing
    control.yaml   every knob for model predictive control (only needed for --task control)

This file reads them, checks that they fit together, and gives everything back in one
`System` object. If something is wrong it stops with an error message in plain English,
BEFORE any slow work starts.

Example
-------
    from tether.load_equation import load_system

    system = load_system("equations/my_system")
    print(system.state_names)      # for example ['angle', 'speed']
    print(system.input_names)      # for example ['torque']
    print(system.time_step)        # 0.1
"""

import importlib.util
import math
from pathlib import Path

import yaml

from tether.input_signals import SIGNAL_TYPES
from tether.simulation_methods import SIMULATION_METHODS


class System:
    """
    Everything the library needs to know about one system, in one place.

    Attributes
    ----------
    name : str
        Name of the system folder, for example "my_system".
    folder : Path
        The system folder.
    state_names : list of str
        Names of the state variables, in order (from equation.py).
    input_names : list of str
        Names of the control inputs, in order (from equation.py).
    equation : function
        equation(state, control) -> list of rates of change (from equation.py).
    settings : dict
        Everything in config.yaml.
    control_settings : dict or None
        Everything in control.yaml (None if the file does not exist).
    time_step : float
        Seconds between two steps (from config.yaml, data.time_step).
    module : module or None
        The loaded equation.py itself (used to find an optional custom input-signal function).
    """

    def __init__(self, name, folder, state_names, input_names, equation, settings, control_settings, module=None):
        self.name = name
        self.folder = folder
        self.state_names = state_names
        self.input_names = input_names
        self.equation = equation
        self.settings = settings
        self.control_settings = control_settings
        self.time_step = float(settings["data"]["time_step"])
        self.module = module

    def number_of_states(self):
        """How many state variables the system has (the length of state_names)."""
        return len(self.state_names)

    def number_of_inputs(self):
        """How many control inputs the system has (the length of input_names)."""
        return len(self.input_names)


# ==========================================================================================================
# Small reading helpers
# ==========================================================================================================
def load_yaml_file(path):
    """
    Read a YAML file into a Python dictionary.

    Parameters
    ----------
    path : str or Path
        The YAML file.

    Returns
    -------
    dict
        The settings. An empty file gives an empty dictionary.

    Example
    -------
        settings = load_yaml_file("equations/my_system/config.yaml")
        print(settings["training"]["epochs"])     # 80
    """
    with open(path) as file:
        settings = yaml.safe_load(file)

    if settings is None:
        settings = {}

    return settings


def load_python_file(path):
    """
    Load a Python file (like equation.py) as a module, so we can read its variables and functions.

    Parameters
    ----------
    path : Path
        The .py file.

    Returns
    -------
    module
        The loaded file. Its contents are attributes, for example module.state_names.
    """
    # Step 1: tell Python where the file is and give it a module name
    spec = importlib.util.spec_from_file_location("user_equation", str(path))

    # Step 2: create an empty module from that description
    module = importlib.util.module_from_spec(spec)

    # Step 3: run the file, which fills the module with its variables and functions
    spec.loader.exec_module(module)

    return module


# ==========================================================================================================
# Checks
# ==========================================================================================================
def stop(message):
    """
    Stop the program with a plain-English error message.

    Parameters
    ----------
    message : str
        What is wrong and how to fix it.
    """
    raise ValueError("\n\nPROBLEM IN YOUR SYSTEM FILES:\n  " + message + "\n")


def check_list_of_names(value, what, file_name):
    """
    Check that `value` is a non-empty list of text names.

    Parameters
    ----------
    value : anything
        The value found in the file.
    what : str
        Its name, for example "state_names" (used in the error message).
    file_name : str
        The file it came from (used in the error message).
    """
    if not isinstance(value, list):
        stop(f"In {file_name}, '{what}' must be a list, for example {what} = [\"angle\", \"speed\"].")

    if len(value) == 0:
        stop(f"In {file_name}, '{what}' is empty. Give at least one name.")

    for name in value:
        if not isinstance(name, str):
            stop(f"In {file_name}, every entry of '{what}' must be text in quotes. Found: {name!r}")


def check_every_name_present(names, settings_part, setting_name, file_name):
    """
    Check that a settings block has exactly one entry for every name.

    Example: data.start_range must have a range for "angle" AND for "speed".

    Parameters
    ----------
    names : list of str
        The names that must appear (state names or input names).
    settings_part : dict
        The block from the YAML file, for example {"angle": [-1.0, 1.0], "speed": [-2.0, 2.0]}.
    setting_name : str
        Name of the block, for the error message.
    file_name : str
        The file, for the error message.
    """
    if not isinstance(settings_part, dict):
        stop(f"In {file_name}, '{setting_name}' must list one value per name, for example:\n"
             f"    {setting_name}:\n      {names[0]}: ...")

    # Step 1: every name must be there
    for name in names:
        if name not in settings_part:
            stop(f"In {file_name}, '{setting_name}' has no entry for '{name}'. "
                 f"It needs one entry for each of: {names}")

    # Step 2: no unknown names (usually a typing mistake)
    for key in settings_part:
        if key not in names:
            stop(f"In {file_name}, '{setting_name}' has an entry '{key}', but that name is not in "
                 f"equation.py. Known names: {names}")


def check_equation_runs(equation, state_names, input_names, settings):
    """
    Call the equation once with simple numbers and check what comes back.

    The test state is the middle of every start range; the test input is the middle of every input
    signal (input_centre). The equation must return one finite number per state.

    Parameters
    ----------
    equation : function
        The user's equation(state, control).
    state_names, input_names : list of str
    settings : dict
        Everything in config.yaml.
    """
    data_settings = settings["data"]

    # Step 1: a test state: the middle of each start range
    test_state = []
    for name in state_names:
        low = float(data_settings["start_range"][name][0])
        high = float(data_settings["start_range"][name][1])
        middle = (low + high) / 2.0
        test_state.append(middle)

    # Step 2: a test input: the centre of each input signal
    test_control = []
    for name in input_names:
        centre = float(data_settings["input_centre"][name])
        test_control.append(centre)

    # Step 3: call the equation
    try:
        rates = equation(test_state, test_control)
    except Exception as error:
        stop(f"Calling equation(state, control) failed with this error:\n    {error!r}\n"
             f"  Test state {test_state}, test control {test_control}.")

    # Step 4: check the answer
    if not isinstance(rates, (list, tuple)):
        stop("equation(state, control) must return a list, for example  return [d_angle, d_speed]")

    if len(rates) != len(state_names):
        stop(f"equation(state, control) returned {len(rates)} values, but state_names has "
             f"{len(state_names)} names {state_names}. Return one rate of change per state.")

    for index in range(len(rates)):
        value = float(rates[index])
        if not math.isfinite(value):
            stop(f"equation(state, control) returned a non-finite value ({value}) for "
                 f"'{state_names[index]}' at the test state {test_state}.")


def check_config(settings, state_names, input_names):
    """
    Check that config.yaml has every block and every name it needs.

    Parameters
    ----------
    settings : dict
        Everything in config.yaml.
    state_names, input_names : list of str
    """
    file_name = "config.yaml"

    # Step 1: the four main blocks
    for block in ["data", "model", "training", "prediction"]:
        if block not in settings:
            stop(f"{file_name} has no '{block}:' block. Copy it from an example system's config.yaml in equations/.")

    data_settings = settings["data"]

    # Step 2: one start range per state, one centre and one amplitude per input
    check_every_name_present(state_names, data_settings.get("start_range"), "data.start_range", file_name)
    check_every_name_present(input_names, data_settings.get("input_centre"), "data.input_centre", file_name)
    check_every_name_present(input_names, data_settings.get("input_amplitude"), "data.input_amplitude",
                             file_name)

    # Step 2b: the input signal type (its knobs are optional: every type has defaults)
    signal_settings = data_settings.get("input_signal")
    if not isinstance(signal_settings, dict):
        stop(f"{file_name} needs a data.input_signal block, for example\n    input_signal:\n      type: multisine")
    signal_type = signal_settings.get("type", "multisine")
    if signal_type not in SIGNAL_TYPES:
        stop(f"In {file_name}, data.input_signal.type must be one of {SIGNAL_TYPES} (found '{signal_type}').")

    # Step 2c: the optional simulation block
    simulation = settings.get("simulation")
    if simulation is not None:
        method = simulation.get("method", "euler")
        if method not in SIMULATION_METHODS:
            stop(f"In {file_name}, simulation.method must be one of {SIMULATION_METHODS} (found '{method}').")
        if int(simulation.get("substeps", 1)) < 1:
            stop(f"In {file_name}, simulation.substeps must be at least 1.")
        limits = simulation.get("lower_limits")
        if limits is not None:
            if not isinstance(limits, dict):
                stop(f"In {file_name}, simulation.lower_limits must list state names, for example  some_state: 0.0")
            for key in limits:
                if key not in state_names:
                    stop(f"In {file_name}, simulation.lower_limits has '{key}', which is not one of {state_names}.")

    # Step 3: the time step must be a positive number
    time_step = float(data_settings.get("time_step", 0.0))
    if time_step <= 0.0:
        stop(f"In {file_name}, data.time_step must be a positive number of seconds, for example 0.1.")

    # Step 4: the horizon knobs must make sense
    training = settings["training"]
    start = int(training["horizon_start"])
    final = int(training["horizon_final"])
    if start < 1:
        stop(f"In {file_name}, training.horizon_start must be at least 1.")
    if final < start:
        stop(f"In {file_name}, training.horizon_final ({final}) must not be smaller than "
             f"training.horizon_start ({start}).")

    horizons_to_test = settings["prediction"]["horizons_to_test"]
    if not isinstance(horizons_to_test, list) or len(horizons_to_test) == 0:
        stop(f"In {file_name}, prediction.horizons_to_test must be a list, for example [10, 20, 50, 100].")

    # Step 5: the optional brand-new test data (only checked when it is switched on)
    new_test = settings["prediction"].get("new_test_data")
    if new_test is not None and bool(new_test.get("use", False)):
        if new_test.get("seed") is None:
            stop(f"In {file_name}, prediction.new_test_data needs a seed, for example  seed: 777")
        if new_test.get("start_range") is not None:
            check_every_name_present(state_names, new_test["start_range"],
                                     "prediction.new_test_data.start_range", file_name)
        if new_test.get("input_amplitude") is not None:
            check_every_name_present(input_names, new_test["input_amplitude"],
                                     "prediction.new_test_data.input_amplitude", file_name)


def check_control_file(control_settings, state_names, input_names):
    """
    Check that control.yaml has one value per state and per input where it needs them.

    Parameters
    ----------
    control_settings : dict
        Everything in control.yaml.
    state_names, input_names : list of str
    """
    file_name = "control.yaml"

    for block in ["task", "planner", "pass_rules"]:
        if block not in control_settings:
            stop(f"{file_name} has no '{block}:' block. Copy it from an example system's control.yaml in equations/.")

    task = control_settings["task"]
    planner = control_settings["planner"]

    check_every_name_present(state_names, task.get("goal_state"), "task.goal_state", file_name)
    check_every_name_present(state_names, task.get("start_range"), "task.start_range", file_name)
    check_every_name_present(state_names, planner.get("state_weights"), "planner.state_weights", file_name)
    check_every_name_present(state_names, planner.get("final_state_weights"), "planner.final_state_weights",
                             file_name)
    check_every_name_present(input_names, planner.get("input_change_weights"),
                             "planner.input_change_weights", file_name)
    check_every_name_present(input_names, planner.get("input_limits"), "planner.input_limits", file_name)

    # task.scored_state: one state name, or a list of state names
    scored_state = task.get("scored_state")
    if isinstance(scored_state, str):
        scored_list = [scored_state]
    elif isinstance(scored_state, list) and len(scored_state) > 0:
        scored_list = scored_state
    else:
        stop(f"In {file_name}, task.scored_state must be a state name or a list of state names from "
             f"{state_names}.")
    for name in scored_list:
        if name not in state_names:
            stop(f"In {file_name}, task.scored_state has '{name}', which is not one of {state_names}.")


# ==========================================================================================================
# The main function
# ==========================================================================================================
def load_system(folder):
    """
    Read and check one system folder.

    Parameters
    ----------
    folder : str or Path
        The system folder, for example "equations/my_system".

    Returns
    -------
    System
        Everything about the system in one object.

    Example
    -------
        system = load_system("equations/my_system")
        rates = system.equation([1.0, 0.0], [0.0])
        print(rates)       # one rate of change per state
    """
    folder = Path(folder).resolve()

    # Step 1: the folder and its files must exist
    if not folder.is_dir():
        stop(f"The system folder {folder} does not exist.")

    equation_path = folder / "equation.py"
    config_path = folder / "config.yaml"
    control_path = folder / "control.yaml"

    if not equation_path.exists():
        stop(f"{folder} has no equation.py file.")
    if not config_path.exists():
        stop(f"{folder} has no config.yaml file.")

    # Step 2: read equation.py and take out its three parts
    module = load_python_file(equation_path)

    if not hasattr(module, "state_names"):
        stop("equation.py has no 'state_names' list.")
    if not hasattr(module, "input_names"):
        stop("equation.py has no 'input_names' list.")
    if not hasattr(module, "equation"):
        stop("equation.py has no function called 'equation'.")

    state_names = module.state_names
    input_names = module.input_names
    equation = module.equation

    check_list_of_names(state_names, "state_names", "equation.py")
    check_list_of_names(input_names, "input_names", "equation.py")

    if not callable(equation):
        stop("In equation.py, 'equation' must be a function: def equation(state, control): ...")

    # Step 3: read config.yaml and check it
    settings = load_yaml_file(config_path)
    check_config(settings, state_names, input_names)

    # Step 4: call the equation once to make sure it works
    check_equation_runs(equation, state_names, input_names, settings)

    # Step 5: read control.yaml if it exists (it is only needed for model predictive control)
    if control_path.exists():
        control_settings = load_yaml_file(control_path)
        check_control_file(control_settings, state_names, input_names)
    else:
        control_settings = None

    # Step 6: put everything into one object
    system = System(
        name=folder.name,
        folder=folder,
        state_names=state_names,
        input_names=input_names,
        equation=equation,
        settings=settings,
        control_settings=control_settings,
        module=module,
    )

    return system
