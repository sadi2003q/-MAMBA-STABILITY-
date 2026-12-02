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

CONTROLLER_LABELS = {
    "no_control": "No control (input = 0)",
    "true_equation_mpc": "Predictive control, true equation",
    "tether_mpc": "Predictive control, Tether",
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


def make_control_summary(system_name, scored_state, per_controller, decision, check, pass_rules,
                         time_step, planning_horizon, quick):
    """
    The plain-language summary of a control run.

    Parameters
    ----------
    system_name : str
    scored_state : str
        Name of the scored state (task.scored_state).
    per_controller : dict
    decision : dict
        From apply_pass_rules().
    check : dict
        From the predictor check (errors of Tether's plans on test data).
    pass_rules : dict
    time_step : float
    planning_horizon : int
    quick : bool

    Returns
    -------
    str
    """
    lines = []

    if quick:
        lines.append(f"CONTROL RESULT — {system_name}   (QUICK MODE: code check only — do not read the numbers)")
    else:
        lines.append(f"CONTROL RESULT — {system_name}")
    lines.append("")

    # Part 1: the table
    lines.append(f"  {'':36s} {'At rest':>10s} {'Tracking error':>15s} {'Settle time':>12s} "
                 f"{'Final distance':>15s} {'Planning time':>14s}")
    lines.append(f"  {'':36s} {'':>10s} {'(smaller=better)':>15s} {'(seconds)':>12s} "
                 f"{'(median)':>15s} {'(1 system)':>14s}")
    for name, summary in per_controller.items():
        at_rest_text = f"{summary['at_rest']} of {summary['starts']}"
        if math.isnan(summary["median_planning_seconds"]):
            planning_text = "—"
        else:
            planning_text = f"{summary['median_planning_seconds'] * 1000:.0f} ms"
        lines.append(f"  {CONTROLLER_LABELS[name]:36s} {at_rest_text:>10s} "
                     f"{format_number(summary['median_tracking_error']):>15s} "
                     f"{format_number(summary['median_settle_time']):>12s} "
                     f"{format_number(summary['median_final_distance']):>15s} {planning_text:>14s}")
    lines.append(f"  Tracking error = sum over time of ({scored_state} - goal)^2. Numbers are medians over the "
                 f"starting points.")
    for name, summary in per_controller.items():
        if summary["blew_up"] > 0:
            lines.append(f"  {CONTROLLER_LABELS[name]}: {summary['blew_up']} of {summary['starts']} runs blew up.")
    lines.append("")

    # Part 2: what it means
    tether = per_controller["tether_mpc"]
    lines.append("What this means:")
    lines.append(f"  • Tether against the true equation: tracking error {decision['percent_vs_true']:+.0f}% "
                 f"(the rule allows up to +{float(pass_rules['max_error_above_true_percent']):.0f}%).")
    lines.append(f"  • Tether's planning error on test data: {check['tether_first_step']:.4f} after 1 step, "
                 f"{check['tether_last_step']:.4f} after {planning_horizon} steps "
                 f"(typical state size {check['typical_state_size']:.2f}).")
    lines.append(f"  • Planning must finish within the time step ({time_step} s): Tether needs "
                 f"{tether['median_planning_seconds'] * 1000:.0f} ms per step.")
    lines.append("")

    # Part 3: the decision
    if decision["passed"]:
        lines.append("Decision: PASSED (all at rest, tracking error within the limit, planning fast enough).")
    else:
        reasons = []
        if not decision["all_at_rest"]:
            reasons.append("not every start came to rest")
        if not decision["error_within_limit"]:
            reasons.append("tracking error above the limit")
        if not decision["planning_fast_enough"]:
            reasons.append("planning too slow")
        lines.append("Decision: NOT YET (" + "; ".join(reasons) + ").")

    return "\n".join(lines)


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
