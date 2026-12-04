"""
The two prediction tasks, each in one function:

    train_system()    read the system -> make data -> train -> test -> report -> pictures
    predict_system()  read the system -> load a TRAINED model (no training) -> test -> report -> pictures

run.py calls them. You can also call them yourself from Python or a notebook:

    from tether.pipeline import train_system, predict_system
    run_folder = train_system("equations/my_system")
    run_folder = predict_system("equations/my_system")      # uses the newest trained model
"""

import copy
import time
from pathlib import Path

import torch
import yaml

from tether.console import ConsoleLog, short_path
from tether.input_signals import SIGNAL_TYPES
from tether.simulation_methods import SIMULATION_METHODS
from tether.load_equation import check_every_name_present, load_system, stop
from tether.make_data import build_dataset, describe_test_data, make_new_test_trajectory, resimulate_with_method
from tether.model import count_parameters, load_model, save_model
from tether.predict import example_prediction, test_horizons
from tether.report import (prediction_summary_parts, save_json, save_training_log, show_summary,
                           training_summary_parts)
from tether.training import train_tether
from tether.visualize import (plot_error_vs_step, plot_phase_picture, plot_training_curves,
                              plot_true_vs_predicted_over_time)


def pick_device(name):
    """
    Turn a device name into a torch.device.

    Parameters
    ----------
    name : str
        "cpu" (the processor), "cuda" (an NVIDIA graphics card) or "auto" (graphics card if there is one).

    Returns
    -------
    torch.device

    Example
    -------
        pick_device("cpu")    # torch.device("cpu")
    """
    name = str(name).lower()

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("You asked for --device cuda, but there is no NVIDIA graphics card here.")

    return torch.device(name)


def describe_device(device):
    """Plain name of a device, for the screen and the summary."""
    if device.type == "cuda":
        return f"graphics card ({torch.cuda.get_device_name(device)})"
    return "processor"


def make_run_folder(results_root, system_name, task, quick):
    """
    Make a new, empty folder for this run, named after the date and time.

    Parameters
    ----------
    results_root : Path
        The results/ folder.
    system_name : str
        For example "my_system".
    task : str
        "training" or "control".
    quick : bool
        Quick runs get "_quick" at the end of the name.

    Returns
    -------
    Path   for example results/my_system/training/2026-12-02_15-01-33

    Example
    -------
        folder = make_run_folder(Path("results"), "my_system", "training", False)
    """
    name = time.strftime("%Y-%m-%d_%H-%M-%S")
    if quick:
        name = name + "_quick"

    folder = Path(results_root) / system_name / task / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def find_newest_model(results_root, system_name, quick):
    """
    The model.pt of the newest training run of a system.

    Parameters
    ----------
    results_root : Path
    system_name : str
    quick : bool
        False = ignore quick (code-check) runs. True = take the newest run of any kind.

    Returns
    -------
    Path or None   (None if there is no trained model yet)

    Example
    -------
        path = find_newest_model(Path("results"), "my_system", False)
    """
    training_folder = Path(results_root) / system_name / "training"
    if not training_folder.is_dir():
        return None

    # Step 1: every run folder that has a model.pt
    candidates = []
    for run_folder in training_folder.iterdir():
        model_path = run_folder / "model.pt"
        if not model_path.exists():
            continue
        if run_folder.name.endswith("_quick") and not quick:
            continue
        candidates.append(run_folder)

    if len(candidates) == 0:
        return None

    # Step 2: folder names start with the date and time, so the largest name is the newest run
    candidates.sort(key=lambda folder: folder.name)
    newest = candidates[-1]
    return newest / "model.pt"


def check_signal_type(signal_type):
    """
    Stop with a clear message if `signal_type` is not a known input signal type.

    Example
    -------
        check_signal_type("chirp")     # fine
        check_signal_type("chrip")     # stops: unknown type
    """
    if signal_type not in SIGNAL_TYPES:
        stop(f"--input-signal must be one of {SIGNAL_TYPES} (found '{signal_type}').")


def check_simulation_method(method):
    """
    Stop with a clear message if `method` is not a known simulation method.

    Example
    -------
        check_simulation_method("heun")      # fine
        check_simulation_method("rk4")       # stops: unknown method (write runge_kutta_4)
    """
    if method not in SIMULATION_METHODS:
        stop(f"--simulation-method must be one of {SIMULATION_METHODS} (found '{method}').")


def configured_simulation_method(settings):
    """
    The simulation method written in a config (simulation.method), or "euler" if there is none.

    Example
    -------
        configured_simulation_method({"simulation": {"method": "runge_kutta_4"}})    # "runge_kutta_4"
        configured_simulation_method({})                                            # "euler"
    """
    block = settings.get("simulation")
    if block is None:
        return "euler"
    return str(block.get("method", "euler"))


def train_system(system_folder, results_root="results", device_name=None, quick=False, input_signal=None,
                 simulation_method=None):
    """
    Train and test Tether for one system, and save everything.

    Parameters
    ----------
    system_folder : str or Path
        For example "equations/my_system".
    results_root : str or Path
        Where results/ is.
    device_name : str or None
        "cpu", "cuda" or "auto". None = use `device` from config.yaml.
    quick : bool
        True = code check only (2 epochs, few windows). Never read the numbers of a quick run.
    input_signal : str or None
        Another input signal type for the training data, for this run only (for example "chirp").
        None = data.input_signal.type from config.yaml.
    simulation_method : str or None
        Another simulation method for ALL the data of this run (training, validation, test), for example
        "heun". It is saved with the model, so predict and control use it too by default.
        None = simulation.method from config.yaml.

    Returns
    -------
    Path   the run folder (holds model.pt, metrics.json, summary.md, log.txt, plots/)

    Example
    -------
        run_folder = train_system("equations/my_system", device_name="cpu")
        run_folder = train_system("equations/my_system", input_signal="chirp")
    """
    # ------------------------------------------------------------------
    # Step 1: read and check the system files
    # ------------------------------------------------------------------
    system = load_system(system_folder)

    # Step 1b: the command-line input signal replaces the one in config.yaml (this run only;
    # config_used.yaml in the run folder records the one really used)
    if input_signal is not None:
        check_signal_type(input_signal)
        system.settings["data"]["input_signal"]["type"] = input_signal

    # Step 1c: the command-line simulation method replaces the one in config.yaml (this run only;
    # config_used.yaml and the saved model record the one really used)
    method_in_config = configured_simulation_method(system.settings)
    if simulation_method is not None:
        check_simulation_method(simulation_method)
        if system.settings.get("simulation") is None:
            system.settings["simulation"] = {}
        system.settings["simulation"]["method"] = simulation_method

    # ------------------------------------------------------------------
    # Step 2: run folder, log file, device
    # ------------------------------------------------------------------
    run_folder = make_run_folder(results_root, system.name, "training", quick)
    log = ConsoleLog(run_folder / "log.txt")

    if device_name is None:
        device_name = system.settings.get("device", "cpu")
    device = pick_device(device_name)

    # The set-up details go to log.txt only (the screen shows progress bars and the final table)
    log.detail(f"Tether — training on {system.name}  (quick mode: {quick})")
    log.detail(f"States: {system.state_names}   Inputs: {system.input_names}   "
               f"Time step: {system.time_step} s   Device: {describe_device(device)}")

    # Step 2a: say which simulation method makes the data (on screen only if it was changed for this run)
    method_used = configured_simulation_method(system.settings)
    if simulation_method is not None and simulation_method != method_in_config:
        log.say(f"Simulation method: {method_used} (this run only; config.yaml says {method_in_config})")
    else:
        log.detail(f"Simulation method: {method_used}")

    # Step 2b: keep an exact copy of the knobs used, next to the results
    with open(run_folder / "config_used.yaml", "w") as file:
        yaml.safe_dump(system.settings, file, sort_keys=False)

    # ------------------------------------------------------------------
    # Step 3: make the data from the equation
    # ------------------------------------------------------------------
    dataset = build_dataset(system, quick=quick, show_progress=True)
    log.detail(f"Training windows: {dataset['train_states'].shape[0]:,}   "
               f"Validation windows: {dataset['validation_states'].shape[0]:,}")
    log.detail(f"Normalisation numbers: {dataset['normaliser'].to_dictionary()}")
    log.detail(f"Typical one-step change (normalised): {dataset['increment_spread'].tolist()}")

    # ------------------------------------------------------------------
    # Step 4: train
    # ------------------------------------------------------------------
    model, record = train_tether(system, dataset, device, log, quick=quick)
    number_of_parameters = count_parameters(model)

    save_model(run_folder / "model.pt", model, system, dataset["normaliser"])
    save_training_log(record["rows"], run_folder / "train_log.csv")

    # ------------------------------------------------------------------
    # Step 5: test at every horizon
    # ------------------------------------------------------------------
    horizon_results = test_horizons(model, system, dataset, device, quick=quick, show_progress=True)

    # ------------------------------------------------------------------
    # Step 6: numbers
    # ------------------------------------------------------------------
    metrics = {}
    metrics["system"] = system.name
    metrics["quick"] = bool(quick)
    metrics["device"] = describe_device(device)
    metrics["parameters"] = number_of_parameters
    metrics["horizons"] = horizon_results
    metrics["training"] = {
        "best_epoch": record["best_epoch"],
        "best_validation_loss": record["best_validation_loss"],
        "epochs_run": len(record["rows"]),
        "minutes": record["minutes"],
        "diverged": record["diverged"],
        "bad_batches": record["bad_batches"],
    }
    save_json(metrics, run_folder / "metrics.json")

    # ------------------------------------------------------------------
    # Step 7: pictures
    # ------------------------------------------------------------------
    plots_folder = run_folder / "plots"
    plots_folder.mkdir(exist_ok=True)

    longest_horizon = 0
    for result in horizon_results:
        longest_horizon = max(longest_horizon, result["horizon"])

    example = example_prediction(model, system, dataset, device, longest_horizon)
    plot_true_vs_predicted_over_time(example, system.state_names, system.time_step,
                                     plots_folder / "true_vs_predicted_over_time.png")
    plot_phase_picture(example, system.state_names, plots_folder / "phase_picture.png")
    plot_error_vs_step(horizon_results, int(system.settings["training"]["horizon_final"]),
                       plots_folder / "error_vs_step.png")
    plot_training_curves(record["rows"], plots_folder / "training_curves.png")

    # ------------------------------------------------------------------
    # Step 8: the summary (screen + log.txt + summary.md) and finish
    # ------------------------------------------------------------------
    parts = training_summary_parts(system, horizon_results, record, number_of_parameters,
                                   describe_device(device), quick)
    show_summary(parts, run_folder, log)
    log.close()

    return run_folder


def predict_system(system_folder, results_root="results", model_path=None, device_name=None, quick=False,
                   new_test_data=None, test_seed=None, input_signal=None, simulation_method=None):
    """
    Load a TRAINED Tether model (no training) and run the prediction test again.

    Useful after changing prediction.horizons_to_test in config.yaml, for example to [50, 100, 200].

    Which settings are used:
        - prediction block (horizons_to_test, max_test_windows): from the CURRENT config.yaml
        - everything else (data, model, training): from the config SAVED with the model,
          so the test trajectory is exactly the one the model was tested on before

    Parameters
    ----------
    system_folder : str or Path
        For example "equations/my_system".
    results_root : str or Path
    model_path : str, Path or None
        The trained model.pt. None = the newest training run of this system.
    device_name : str or None
        "cpu", "cuda" or "auto". None = use `device` from config.yaml.
    quick : bool
        True = only a few test windows (code check).
    new_test_data : bool or None
        True / False = switch prediction.new_test_data.use on / off for this run only.
        None = use the value in config.yaml.
    test_seed : int or None
        The seed of the new test trajectory for this run only. None = the seed in config.yaml.
    input_signal : str or None
        The input signal type of the NEW test trajectory, for this run only (for example "chirp", to test on a
        signal the model was never trained on). Only used together with new test data.
    simulation_method : str or None
        Simulate the TEST trajectory (the usual one, or the new one) with another simulation method, for this
        run only: the same start and the same inputs, only the stepping method changes. The training data
        (and so the normalisation numbers) stay exactly as the model was trained.
        None = the method the model was trained with.

    Returns
    -------
    Path   the run folder (holds metrics.json, summary.md, log.txt, plots/)

    Example
    -------
        run_folder = predict_system("equations/my_system")
        run_folder = predict_system("equations/my_system", new_test_data=True, test_seed=778)
        run_folder = predict_system("equations/my_system", new_test_data=True, input_signal="chirp")
    """
    # ------------------------------------------------------------------
    # Step 1: read and check the system files
    # ------------------------------------------------------------------
    system = load_system(system_folder)
    current_prediction_settings = copy.deepcopy(system.settings["prediction"])

    # Step 1b: the command-line options override the new_test_data block of config.yaml (this run only)
    if current_prediction_settings.get("new_test_data") is None:
        current_prediction_settings["new_test_data"] = {"use": False, "seed": 777}
    new_test_block = current_prediction_settings["new_test_data"]

    if new_test_data is not None:
        new_test_block["use"] = bool(new_test_data)
    if test_seed is not None:
        new_test_block["seed"] = int(test_seed)
    if input_signal is not None:
        check_signal_type(input_signal)
        new_test_block["input_signal"] = input_signal
        if not bool(new_test_block.get("use", False)):
            print("Note: --input-signal only changes NEW test data; add --new-test-data yes to use it. Ignored here.")
    if simulation_method is not None:
        check_simulation_method(simulation_method)

    # Step 1c: if the new test data is switched on, its optional ranges must name every state / input
    if bool(new_test_block.get("use", False)):
        if new_test_block.get("start_range") is not None:
            check_every_name_present(system.state_names, new_test_block["start_range"],
                                     "prediction.new_test_data.start_range", "config.yaml")
        if new_test_block.get("input_amplitude") is not None:
            check_every_name_present(system.input_names, new_test_block["input_amplitude"],
                                     "prediction.new_test_data.input_amplitude", "config.yaml")

    if device_name is None:
        device_name = system.settings.get("device", "cpu")
    device = pick_device(device_name)

    # ------------------------------------------------------------------
    # Step 2: run folder and log file
    # ------------------------------------------------------------------
    run_folder = make_run_folder(results_root, system.name, "predict", quick)
    log = ConsoleLog(run_folder / "log.txt")

    log.detail(f"Tether — prediction test on {system.name}, no training  (quick mode: {quick})")

    # ------------------------------------------------------------------
    # Step 3: the trained model
    # ------------------------------------------------------------------
    if model_path is None:
        model_path = find_newest_model(results_root, system.name, quick)
        if model_path is None:
            training_folder = Path(results_root) / system.name / "training"
            log.say(f"No trained model found in {short_path(training_folder)}.")
            log.say("Train one first:  python run.py --system " + system.name + " --task train")
            log.close()
            raise SystemExit(1)

    model_path = Path(model_path)
    model, saved = load_model(model_path, device)
    log.detail(f"Tether model: {model_path}  ({count_parameters(model):,} parameters)")
    log.detail(f"Device: {describe_device(device)}")

    # ------------------------------------------------------------------
    # Step 4: settings: the saved ones, with the CURRENT prediction block
    # ------------------------------------------------------------------
    settings = copy.deepcopy(saved["config"])
    settings["prediction"] = current_prediction_settings
    system.settings = settings
    system.time_step = float(settings["data"]["time_step"])

    with open(run_folder / "config_used.yaml", "w") as file:
        yaml.safe_dump(settings, file, sort_keys=False)
    log.detail(f"Model path: {model_path.resolve()}")
    log.detail(f"Horizons to test: {current_prediction_settings['horizons_to_test']}")

    # ------------------------------------------------------------------
    # Step 5: rebuild the data (the same data seed -> the same test trajectory as after training)
    # ------------------------------------------------------------------
    dataset = build_dataset(system, quick=quick, show_progress=True)

    # Step 5b: if asked, swap in a BRAND-NEW test trajectory (prediction.new_test_data in config.yaml).
    # The normalisation numbers stay the training ones, so the test is fair.
    new_test_settings = current_prediction_settings.get("new_test_data")
    use_new_test_data = False
    if new_test_settings is not None:
        use_new_test_data = bool(new_test_settings.get("use", False))

    if use_new_test_data:
        new_states, new_inputs = make_new_test_trajectory(system, new_test_settings)
        dataset["trajectories"]["test"] = (new_states, new_inputs)
        test_data_text = describe_test_data(system, new_test_settings)
    else:
        test_data_text = describe_test_data(system, None)

    # Step 5c: if asked, simulate the test trajectory again with another simulation method
    # (the same start and the same inputs; the training data and normalisation numbers are not touched)
    trained_method = configured_simulation_method(system.settings)
    if simulation_method is not None and simulation_method != trained_method:
        old_states, test_inputs = dataset["trajectories"]["test"]
        new_states = resimulate_with_method(system, old_states, test_inputs, simulation_method)
        dataset["trajectories"]["test"] = (new_states, test_inputs)
        test_data_text = test_data_text + f", simulated with {simulation_method} (training: {trained_method})"
        log.say(f"Simulation method of the test data: {simulation_method} (the model was trained on {trained_method})")
    log.detail(test_data_text)

    # ------------------------------------------------------------------
    # Step 6: the prediction test at every horizon
    # ------------------------------------------------------------------
    horizon_results = test_horizons(model, system, dataset, device, quick=quick, show_progress=True)

    # ------------------------------------------------------------------
    # Step 7: numbers
    # ------------------------------------------------------------------
    metrics = {}
    metrics["system"] = system.name
    metrics["quick"] = bool(quick)
    metrics["device"] = describe_device(device)
    metrics["model"] = str(model_path)
    metrics["parameters"] = count_parameters(model)
    metrics["test_data"] = test_data_text
    metrics["horizons"] = horizon_results
    save_json(metrics, run_folder / "metrics.json")

    # ------------------------------------------------------------------
    # Step 8: pictures (no training curves: nothing was trained)
    # ------------------------------------------------------------------
    plots_folder = run_folder / "plots"
    plots_folder.mkdir(exist_ok=True)

    longest_horizon = 0
    for result in horizon_results:
        longest_horizon = max(longest_horizon, result["horizon"])

    example = example_prediction(model, system, dataset, device, longest_horizon)
    plot_true_vs_predicted_over_time(example, system.state_names, system.time_step,
                                     plots_folder / "true_vs_predicted_over_time.png")
    plot_phase_picture(example, system.state_names, plots_folder / "phase_picture.png")
    plot_error_vs_step(horizon_results, int(settings["training"]["horizon_final"]),
                       plots_folder / "error_vs_step.png")

    # ------------------------------------------------------------------
    # Step 9: the summary (screen + log.txt + summary.md) and finish
    # ------------------------------------------------------------------
    parts = prediction_summary_parts(system, horizon_results, count_parameters(model), model_path,
                                     describe_device(device), quick, test_data_text)
    show_summary(parts, run_folder, log)
    log.close()

    return run_folder
