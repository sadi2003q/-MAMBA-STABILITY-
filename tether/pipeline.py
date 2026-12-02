"""
The whole training task in one function: read the system -> make data -> train -> test -> report -> pictures.

run.py calls train_system(). You can also call it yourself from Python or a notebook:

    from tether.pipeline import train_system
    run_folder = train_system("equations/van_der_pol")
"""

import time
from pathlib import Path

import torch
import yaml

from tether.console import ConsoleLog
from tether.load_equation import load_system
from tether.make_data import build_dataset
from tether.model import count_parameters, save_model
from tether.predict import example_prediction, test_horizons
from tether.report import make_summary, save_json, save_summary, save_training_log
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
        For example "van_der_pol".
    task : str
        "training" or "control".
    quick : bool
        Quick runs get "_quick" at the end of the name.

    Returns
    -------
    Path   for example results/van_der_pol/training/2026-12-02_15-01-33

    Example
    -------
        folder = make_run_folder(Path("results"), "van_der_pol", "training", False)
    """
    name = time.strftime("%Y-%m-%d_%H-%M-%S")
    if quick:
        name = name + "_quick"

    folder = Path(results_root) / system_name / task / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def train_system(system_folder, results_root="results", device_name=None, quick=False):
    """
    Train and test Tether for one system, and save everything.

    Parameters
    ----------
    system_folder : str or Path
        For example "equations/van_der_pol".
    results_root : str or Path
        Where results/ is.
    device_name : str or None
        "cpu", "cuda" or "auto". None = use `device` from config.yaml.
    quick : bool
        True = code check only (2 epochs, few windows). Never read the numbers of a quick run.

    Returns
    -------
    Path   the run folder (holds model.pt, metrics.json, summary.md, log.txt, plots/)

    Example
    -------
        run_folder = train_system("equations/van_der_pol", device_name="cpu")
    """
    # ------------------------------------------------------------------
    # Step 1: read and check the system files
    # ------------------------------------------------------------------
    system = load_system(system_folder)

    # ------------------------------------------------------------------
    # Step 2: run folder, log file, device
    # ------------------------------------------------------------------
    run_folder = make_run_folder(results_root, system.name, "training", quick)
    log = ConsoleLog(run_folder / "log.txt")

    if device_name is None:
        device_name = system.settings.get("device", "cpu")
    device = pick_device(device_name)

    log.say(f"Tether — training on {system.name}")
    if quick:
        log.say("  QUICK MODE: code check only — do not read the numbers")
    log.say(f"  States: {system.state_names}   Inputs: {system.input_names}   "
            f"Time step: {system.time_step} s   Device: {describe_device(device)}")

    # Step 2b: keep an exact copy of the knobs used, next to the results
    with open(run_folder / "config_used.yaml", "w") as file:
        yaml.safe_dump(system.settings, file, sort_keys=False)

    # ------------------------------------------------------------------
    # Step 3: make the data from the equation
    # ------------------------------------------------------------------
    log.say("  Making data from the equation ...")
    dataset = build_dataset(system, quick=quick)
    log.say(f"  Training windows: {dataset['train_states'].shape[0]:,}   "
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
    log.say("  Testing chained prediction at every horizon ...")
    horizon_results = test_horizons(model, system, dataset, device, quick=quick)

    # ------------------------------------------------------------------
    # Step 6: numbers and summary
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

    summary = make_summary(system, horizon_results, record, number_of_parameters, describe_device(device),
                           quick)
    save_summary(summary, run_folder / "summary.md")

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
    # Step 8: show the summary and finish
    # ------------------------------------------------------------------
    log.say("")
    log.say(summary)
    log.say(f"Files: {run_folder}")
    log.close()

    return run_folder
