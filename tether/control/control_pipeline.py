"""
The whole control task in one function: read the system -> load the trained Tether model -> check its
predictions -> run three controllers on the same starting points -> pass rules -> report -> pictures.

run.py calls control_system(). You can also call it yourself:

    from tether.control.control_pipeline import control_system
    run_folder = control_system("equations/my_system")      # uses the newest trained model
"""

from pathlib import Path

import numpy as np
import torch
import yaml

from tether.console import ConsoleLog, progress_bar, short_path
from tether.control.closed_loop import run_closed_loop, run_metrics
from tether.control.control_report import (CONTROLLER_LABELS, apply_pass_rules, control_summary_parts,
                                           save_rows, summarise_controller)
from tether.control.control_visualize import plot_first_start_over_time, plot_paths
from tether.control.controller import PredictiveController
from tether.control.predictors import TetherPredictor, TrueEquationPredictor
from tether.load_equation import load_system
from tether.make_data import build_dataset, normaliser_from_dictionary, read_simulation_settings
from tether.model import count_parameters, load_model
from tether.pipeline import describe_device, find_newest_model, make_run_folder, pick_device
from tether.report import save_json, show_summary
from tether.training import set_seed


# ==========================================================================================================
# Reading control.yaml into lists in state / input order
# ==========================================================================================================
def values_in_order(block, names):
    """
    Turn a {name: value} block into a list in the order of `names`.

    Example
    -------
        values_in_order({"speed": 0.0, "angle": 50.0}, ["angle", "speed"])   # [50.0, 0.0]
    """
    values = []
    for name in names:
        values.append(block[name])
    return values


# ==========================================================================================================
# Check Tether's predictions BEFORE using it for control
# ==========================================================================================================
def predictor_check(tether_predictor, true_predictor, test_states, test_inputs, planning_horizon, windows,
                    device):
    """
    Take pieces of the TEST trajectory (a true start and the true next inputs), ask both predictors where the
    system goes, and compare with where it really went (physical units).

    Why: a mistake in the unit conversion (normalised <-> physical) would make the Tether controller fail for a
    reason that has nothing to do with the model. This check catches it before control starts.

    Parameters
    ----------
    tether_predictor, true_predictor : predictors
    test_states : NumPy [steps + 1, number_of_states]
    test_inputs : NumPy [steps, number_of_inputs]
    planning_horizon : int
    windows : int
        How many pieces to check.
    device : torch.device

    Returns
    -------
    dict with tether_first_step, tether_last_step, true_last_step, typical_state_size, windows
    """
    # Step 1: evenly spaced starting points along the test trajectory
    last_start = len(test_inputs) - planning_horizon - 1
    start_indices = np.linspace(0, last_start, windows).astype(int)

    # Step 2: inputs and true answers, one piece at a time
    starts = []
    plans = []
    truths = []
    for i in start_indices:
        starts.append(test_states[i])
        plans.append(test_inputs[i:i + planning_horizon])
        truths.append(test_states[i + 1:i + planning_horizon + 1])

    x_now = torch.tensor(np.array(starts), dtype=torch.float32, device=device)
    input_plan = torch.tensor(np.array(plans), dtype=torch.float32, device=device)
    truth = np.array(truths)

    # Step 3: predictions
    with torch.no_grad():
        tether_prediction = tether_predictor.predict(x_now, input_plan).cpu().numpy()
        true_prediction = true_predictor.predict(x_now, input_plan).cpu().numpy()

    # Step 4: root-mean-square error at the first and at the last planned step
    def error_at(prediction, step_index):
        difference = prediction[:, step_index, :] - truth[:, step_index, :]
        return float(np.sqrt(np.mean(difference * difference)))

    last = planning_horizon - 1
    result = {}
    result["tether_first_step"] = error_at(tether_prediction, 0)
    result["tether_last_step"] = error_at(tether_prediction, last)
    result["true_last_step"] = error_at(true_prediction, last)
    result["typical_state_size"] = float(np.sqrt(np.mean(truth * truth)))
    result["windows"] = int(len(start_indices))
    return result


# ==========================================================================================================
# The main function
# ==========================================================================================================
def control_system(system_folder, results_root="results", model_path=None, device_name="cpu", quick=False,
                   start_seed=None, simulation_method=None):
    """
    Model predictive control with Tether, compared with the true equation and with no control.

    Parameters
    ----------
    system_folder : str or Path
        For example "equations/my_system". Must contain control.yaml.
    results_root : str or Path
    model_path : str, Path or None
        The trained model.pt. None = the newest training run of this system.
    device_name : str
        "cpu" (recommended: the model is tiny, the processor is fastest) or "cuda".
    quick : bool
        True = code check only (5 starts, 20 steps, 10 solver rounds).
    start_seed : int or None
        Seed of the random starting points. None = `start_seed` in control.yaml.
        A different seed = brand-new starting points (the same for all three controllers).
    simulation_method : str or None
        Another simulation method for the "real" system and for the true-equation controller, this run only
        (for example "heun"). None = the method the model was trained with (saved with the model).

    Returns
    -------
    Path   the run folder

    Example
    -------
        run_folder = control_system("equations/my_system")
        run_folder = control_system("equations/my_system", start_seed=777)    # new starting points
    """
    # ------------------------------------------------------------------
    # Step 1: read the system files
    # ------------------------------------------------------------------
    system = load_system(system_folder)
    if system.control_settings is None:
        raise ValueError(f"{system.folder} has no control.yaml. Copy one from an example system in equations/.")

    control_settings = system.control_settings
    task = control_settings["task"]
    planner = control_settings["planner"]
    pass_rules = control_settings["pass_rules"]
    check_settings = control_settings["predictor_check"]

    # ------------------------------------------------------------------
    # Step 2: run folder, log, device, threads
    # ------------------------------------------------------------------
    run_folder = make_run_folder(results_root, system.name, "control", quick)
    log = ConsoleLog(run_folder / "log.txt")

    set_seed(0)
    device = pick_device(device_name)

    number_of_threads = int(planner["threads"])
    torch.set_num_threads(number_of_threads)

    # The set-up details go to log.txt only (the screen shows progress bars and the final table)
    log.detail(f"Tether — model predictive control on {system.name}  (quick mode: {quick})")
    log.detail(f"Device: {describe_device(device)}   Processor threads: {number_of_threads}")

    with open(run_folder / "control_used.yaml", "w") as file:
        yaml.safe_dump(control_settings, file, sort_keys=False)

    # ------------------------------------------------------------------
    # Step 3: the trained Tether model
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
    normaliser = normaliser_from_dictionary(saved["normaliser"])
    log.detail(f"Tether model: {model_path}  ({count_parameters(model):,} parameters)")
    log.detail(f"Model path: {model_path.resolve()}")

    # The data settings the model was trained with (used to rebuild the test trajectory for the check)
    system.settings = saved["config"]
    system.time_step = float(saved["config"]["data"]["time_step"])

    # ------------------------------------------------------------------
    # Step 4: the two predictors, and the predictor check on test data
    # ------------------------------------------------------------------
    # how the true system is simulated (method, substeps, lower limits): the same as in the data,
    # unless --simulation-method chose another method for this run
    trained_simulation = read_simulation_settings(system)
    simulation = read_simulation_settings(system, method=simulation_method)
    if simulation["method"] != trained_simulation["method"]:
        log.say(f"Simulation method: {simulation['method']} for the real system and the true-equation controller "
                f"(the model was trained on {trained_simulation['method']})")
    else:
        log.detail(f"Simulation method: {simulation['method']}")

    true_predictor = TrueEquationPredictor(system.equation, system.time_step, system.number_of_states(),
                                           system.number_of_inputs(), simulation)
    tether_predictor = TetherPredictor(model, normaliser, device)

    dataset = build_dataset(system, quick=quick, show_progress=True)
    test_states, test_inputs = dataset["trajectories"]["test"]

    planning_horizon = int(planner["planning_horizon"])
    check_windows = int(check_settings["windows"])
    if quick:
        check_windows = 20

    check = predictor_check(tether_predictor, true_predictor, test_states, test_inputs, planning_horizon,
                            check_windows, device)
    log.detail(f"Predictor check ({check['windows']} test pieces, physical units): error after 1 step "
               f"{check['tether_first_step']:.4f}, after {planning_horizon} steps "
               f"{check['tether_last_step']:.4f}  (typical state size {check['typical_state_size']:.2f})")
    log.detail(f"True equation after {planning_horizon} steps (should be about 0): {check['true_last_step']:.2e}")

    # ------------------------------------------------------------------
    # Step 5: the starting points (the same for every controller)
    # ------------------------------------------------------------------
    number_of_starts = int(task["number_of_starts"])
    steps = int(task["steps"])
    timing_steps = int(task["timing_steps"])
    if quick:
        number_of_starts = 5
        steps = 20
        timing_steps = 5

    low = []
    high = []
    for name in system.state_names:
        low.append(float(task["start_range"][name][0]))
        high.append(float(task["start_range"][name][1]))

    # the seed: from the command line (--start-seed) if given, otherwise from control.yaml
    if start_seed is None:
        start_seed = int(task["start_seed"])
    else:
        start_seed = int(start_seed)
    log.detail(f"Starting points: {number_of_starts}, seed {start_seed}")

    rng = np.random.default_rng(start_seed)
    starts = rng.uniform(np.array(low), np.array(high), size=(number_of_starts, system.number_of_states()))

    # ------------------------------------------------------------------
    # Step 6: the three controllers
    # ------------------------------------------------------------------
    goal_state = values_in_order(task["goal_state"], system.state_names)
    state_weights = values_in_order(planner["state_weights"], system.state_names)
    final_state_weights = values_in_order(planner["final_state_weights"], system.state_names)
    input_change_weights = values_in_order(planner["input_change_weights"], system.input_names)
    input_limits = values_in_order(planner["input_limits"], system.input_names)

    goal_state = [float(value) for value in goal_state]
    state_weights = [float(value) for value in state_weights]
    final_state_weights = [float(value) for value in final_state_weights]
    input_change_weights = [float(value) for value in input_change_weights]

    controllers = {}
    controllers["no_control"] = None
    controllers["true_equation_mpc"] = PredictiveController(
        true_predictor, planner, goal_state, state_weights, final_state_weights, input_change_weights,
        input_limits, device, quick)
    controllers["tether_mpc"] = PredictiveController(
        tether_predictor, planner, goal_state, state_weights, final_state_weights, input_change_weights,
        input_limits, device, quick)

    # the scored state(s): one name, or a list of names
    scored_names = task["scored_state"]
    if isinstance(scored_names, str):
        scored_names = [scored_names]
    scored_indices = []
    for name in scored_names:
        scored_indices.append(system.state_names.index(name))
    rest_distance = float(task["rest_distance"])

    # ------------------------------------------------------------------
    # Step 7: run every controller on all starting points at once
    # ------------------------------------------------------------------
    runs = {}
    rows = []
    for name, controller in controllers.items():
        bar = progress_bar(steps, CONTROLLER_LABELS[name], "step")
        run = run_closed_loop(controller, system.equation, system.time_step, starts, steps,
                              system.number_of_inputs(), device, simulation=simulation, bar=bar)
        bar.close()
        runs[name] = run

        for s in range(number_of_starts):
            metrics = run_metrics(run["states"][s], run["inputs"][s], run["blew_up"][s], goal_state,
                                  scored_indices, system.time_step, rest_distance)
            row = {}
            row["controller"] = name
            row["start"] = s
            for i in range(system.number_of_states()):
                row["start_" + system.state_names[i]] = float(starts[s, i])
            row.update(metrics)
            rows.append(row)

        log.detail(f"{name}: total planning time {run['plan_seconds'].sum():.1f} s for "
                   f"{number_of_starts} systems together")

    # ------------------------------------------------------------------
    # Step 8: planning time for ONE system (what a real controller would need)
    # ------------------------------------------------------------------
    planning_seconds = {}
    timing_bar = progress_bar(2 * timing_steps, "Timing (one system)", "step")
    for name, controller in controllers.items():
        if controller is None:
            planning_seconds[name] = float("nan")
            continue
        one_start = starts[:1]
        timing_run = run_closed_loop(controller, system.equation, system.time_step, one_start, timing_steps,
                                     system.number_of_inputs(), device, simulation=simulation, bar=timing_bar)
        planning_seconds[name] = float(np.median(timing_run["plan_seconds"]))
        log.detail(f"{name}: planning time per step for one system, median "
                   f"{planning_seconds[name] * 1000:.1f} ms over {timing_steps} steps")
    timing_bar.close()

    # ------------------------------------------------------------------
    # Step 9: results per controller and the pass rules
    # ------------------------------------------------------------------
    per_controller = {}
    for name in controllers:
        controller_rows = []
        for row in rows:
            if row["controller"] == name:
                controller_rows.append(row)
        summary = summarise_controller(controller_rows)
        summary["median_planning_seconds"] = planning_seconds[name]
        per_controller[name] = summary

    decision = apply_pass_rules(per_controller, pass_rules)

    # ------------------------------------------------------------------
    # Step 10: files
    # ------------------------------------------------------------------
    save_rows(rows, run_folder / "results.csv")

    all_numbers = {}
    all_numbers["system"] = system.name
    all_numbers["quick"] = bool(quick)
    all_numbers["model"] = str(model_path)
    all_numbers["parameters"] = count_parameters(model)
    all_numbers["start_seed"] = start_seed
    all_numbers["predictor_check"] = check
    all_numbers["per_controller"] = per_controller
    all_numbers["decision"] = decision
    save_json(all_numbers, run_folder / "metrics.json")

    # ------------------------------------------------------------------
    # Step 11: pictures
    # ------------------------------------------------------------------
    plots_folder = run_folder / "plots"
    plots_folder.mkdir(exist_ok=True)
    plot_paths(runs, system.state_names, goal_state, plots_folder / "paths.png")
    plot_first_start_over_time(runs, system.state_names, system.input_names, goal_state, system.time_step,
                               plots_folder / "first_start_over_time.png")

    # ------------------------------------------------------------------
    # Step 12: the summary (screen + log.txt + summary.md) and finish
    # ------------------------------------------------------------------
    goal_pieces = []
    for i in range(system.number_of_states()):
        goal_pieces.append(f"{system.state_names[i]} {goal_state[i]:g}")
    goal_text = ", ".join(goal_pieces)

    parts = control_summary_parts(system.name, ", ".join(scored_names), goal_text, number_of_starts,
                                  start_seed, steps * system.time_step, model_path, per_controller, decision, check,
                                  pass_rules, planning_horizon, quick)
    show_summary(parts, run_folder, log)
    log.close()

    return run_folder
