"""
Results of a control run: medians per controller, the pass rules, and the plain-language summary.

Three controllers are always compared, on the same starting points and the same real system:
    no_control          all inputs 0 (shows what the system does on its own)
    true_equation_mpc   predictive control planning with your TRUE equation (best possible reference)
    tether_mpc          predictive control planning with the trained Tether model
"""

import csv
import math

import numpy as np

from tether.console import short_path

# Short names, so the summary table fits in a normal terminal.
# All three are compared on the same starting points:
#   No control     = every input is 0
#   True equation  = predictive control that plans with your true equation (the best possible reference)
#   Tether         = predictive control that plans with the trained Tether model
CONTROLLER_LABELS = {
    "no_control": "No control",
    "true_equation_mpc": "True equation",
    "tether_mpc": "Tether",
}


def median_without_missing(values):
    """
    Median that ignores missing values (NaN). Returns NaN if nothing is left.

    Example
    -------
        median_without_missing([1.0, float("nan"), 3.0])    # 2.0
    """
    clean = []
    for value in values:
        if not math.isnan(value):
            clean.append(value)
    if len(clean) == 0:
        return float("nan")
    return float(np.median(clean))


def summarise_controller(rows):
    """
    Medians and counts over all starting points of ONE controller.

    Parameters
    ----------
    rows : list of dict
        One row per starting point (from run_metrics, plus the controller name).

    Returns
    -------
    dict with starts, at_rest, blew_up, median_tracking_error, median_settle_time,
    median_input_energy, median_final_distance, largest_final_distance
    """
    tracking_errors = []
    settle_times = []
    input_energies = []
    final_distances = []
    at_rest_count = 0
    blew_up_count = 0

    for row in rows:
        tracking_errors.append(row["tracking_error"])
        settle_times.append(row["settle_time"])
        input_energies.append(row["input_energy"])
        final_distances.append(row["final_distance"])
        if row["at_rest"]:
            at_rest_count = at_rest_count + 1
        if row["blew_up"]:
            blew_up_count = blew_up_count + 1

    summary = {}
    summary["starts"] = len(rows)
    summary["at_rest"] = at_rest_count
    summary["blew_up"] = blew_up_count
    summary["median_tracking_error"] = median_without_missing(tracking_errors)
    summary["median_settle_time"] = median_without_missing(settle_times)
    summary["median_input_energy"] = median_without_missing(input_energies)
    summary["median_final_distance"] = median_without_missing(final_distances)
    summary["largest_final_distance"] = float(np.max(final_distances))
    return summary


def apply_pass_rules(per_controller, pass_rules):
    """
    Check the Tether controller against the pass rules in control.yaml (fixed BEFORE running).

    Parameters
    ----------
    per_controller : dict
        controller name -> summary (from summarise_controller, plus median_planning_seconds).
    pass_rules : dict
        The pass_rules block of control.yaml.

    Returns
    -------
    dict with
        "percent_vs_true"     Tether's median tracking error vs the true-equation controller, in percent
                              (positive = Tether is worse)
        "all_at_rest", "error_within_limit", "planning_fast_enough"   True/False for each rule
        "passed"              True only if every rule passes
    """
    true_error = per_controller["true_equation_mpc"]["median_tracking_error"]
    tether = per_controller["tether_mpc"]
    tether_error = tether["median_tracking_error"]

    # Step 1: Tether against the true equation, in percent
    if true_error > 0:
        percent_vs_true = (tether_error - true_error) / true_error * 100.0
    else:
        percent_vs_true = float("nan")

    # Step 2: each rule
    limit_percent = float(pass_rules["max_error_above_true_percent"])
    time_limit = float(pass_rules["max_planning_seconds"])

    if bool(pass_rules["all_reach_rest"]):
        all_at_rest = tether["at_rest"] == tether["starts"]
    else:
        all_at_rest = True

    error_within_limit = (not math.isnan(percent_vs_true)) and percent_vs_true <= limit_percent
    planning_fast_enough = tether["median_planning_seconds"] < time_limit

    decision = {}
    decision["percent_vs_true"] = percent_vs_true
    decision["all_at_rest"] = bool(all_at_rest)
    decision["error_within_limit"] = bool(error_within_limit)
    decision["planning_fast_enough"] = bool(planning_fast_enough)
    decision["passed"] = bool(all_at_rest and error_within_limit and planning_fast_enough)
    return decision


def format_number(value, digits=3):
    """Short text for a number, or a dash if it is missing."""
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}g}"


def pass_or_fail(passed):
    """The word shown next to each pass rule."""
    if passed:
        return "✓ pass"
    return "✗ fail"


def control_summary_parts(system_name, scored_state, goal_text, number_of_starts, start_seed, seconds_per_run,
                          model_path, per_controller, decision, check, pass_rules, planning_horizon, quick):
    """
    What to say after a control run (shown with screen_text / markdown_text from tether.report).

    The screen version must fit in a normal terminal (about 80 characters wide), so every line is short.
    The full numbers of every run (also the final distance to the goal) are in results.csv and metrics.json.

    Parameters
    ----------
    system_name : str
    scored_state : str
        Name(s) of the scored state(s), for example "angle" or "angle, speed".
    goal_text : str
        The goal, for example "angle 0, speed 0".
    number_of_starts : int
    start_seed : int
        The seed that chose the random starting points.
    seconds_per_run : float
    model_path : Path
    per_controller : dict
    decision : dict
        From apply_pass_rules().
    check : dict
        From the predictor check (errors of Tether's plans on test data).
    pass_rules : dict
    planning_horizon : int
    quick : bool

    Returns
    -------
    dict   (title, info, headers, rows, left_aligned, notes)
    """
    # ------------------------------------------------------------------
    # Part 1: title and info lines (one short fact per line)
    # ------------------------------------------------------------------
    title = f"Model predictive control on {system_name}"

    info = []
    if quick:
        info.append("QUICK MODE: code check only, do not read the numbers")
    info.append(f"Goal: {goal_text}")
    info.append(f"{number_of_starts} starting points (seed {start_seed})  ·  {seconds_per_run:g} s each")
    info.append(f"Model: {short_path(model_path)}")

    # ------------------------------------------------------------------
    # Part 2: one short row per controller
    # ------------------------------------------------------------------
    headers = ["Controller", "At rest", "Tracking error", "Settle (s)", "Planning (ms)"]

    rows = []
    for name, summary in per_controller.items():
        # Step 1: planning time in milliseconds (no control has no planning, so a dash)
        planning_seconds = summary["median_planning_seconds"]
        if math.isnan(planning_seconds):
            planning_text = "—"
        else:
            planning_milliseconds = planning_seconds * 1000
            planning_text = f"{planning_milliseconds:.0f}"

        # Step 2: the row
        row = []
        row.append(CONTROLLER_LABELS[name])
        row.append(f"{summary['at_rest']} / {summary['starts']}")
        row.append(format_number(summary["median_tracking_error"]))
        row.append(format_number(summary["median_settle_time"]))
        row.append(planning_text)
        rows.append(row)

    # ------------------------------------------------------------------
    # Part 3: short notes, the pass rules, then the decision
    # ------------------------------------------------------------------
    tether = per_controller["tether_mpc"]
    limit_percent = float(pass_rules["max_error_above_true_percent"])
    limit_ms = float(pass_rules["max_planning_seconds"]) * 1000
    tether_ms = tether["median_planning_seconds"] * 1000

    notes = []
    notes.append("Medians over the starting points. Smaller is better.")
    notes.append("Tracking error = sum over time of (state - goal)^2")
    notes.append(f"Scored states: {scored_state}")

    for name, summary in per_controller.items():
        if summary["blew_up"] > 0:
            notes.append(f"{CONTROLLER_LABELS[name]}: {summary['blew_up']} of {summary['starts']} runs blew up.")

    notes.append("")
    notes.append("Pass rules for Tether:")
    notes.append(f"  {pass_or_fail(decision['all_at_rest'])}  at rest: {tether['at_rest']} of {tether['starts']}")
    notes.append(f"  {pass_or_fail(decision['error_within_limit'])}  error vs true equation: "
                 f"{decision['percent_vs_true']:+.0f}%  (limit +{limit_percent:.0f}%)")
    notes.append(f"  {pass_or_fail(decision['planning_fast_enough'])}  planning: "
                 f"{tether_ms:.0f} ms  (limit {limit_ms:.0f} ms)")

    notes.append("")
    if decision["passed"]:
        notes.append("Decision: PASSED")
    else:
        notes.append("Decision: NOT YET")

    notes.append(f"Tether plan error on test data: {check['tether_first_step']:.4f} after 1 step, "
                 f"{check['tether_last_step']:.4f} after {planning_horizon} steps")
    notes.append(f"(typical state size {check['typical_state_size']:.2f}).")

    parts = {}
    parts["title"] = title
    parts["info"] = info
    parts["headers"] = headers
    parts["rows"] = rows
    parts["left_aligned"] = [0]
    parts["notes"] = notes
    return parts


def save_rows(rows, path):
    """
    Save one row per controller and starting point as a CSV file.

    Parameters
    ----------
    rows : list of dict
    path : Path
    """
    column_names = list(rows[0].keys())
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=column_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
