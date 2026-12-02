"""
Write the results of a training run: numbers, a plain-language summary and the training log.

Files written into the run folder:
    metrics.json      every number (horizon test, training record, model size)
    train_log.csv     one row per epoch
    summary.md        a short, plain-language summary (also printed on the screen)
"""

import csv
import json
import math


def save_json(data, path):
    """
    Save a dictionary as a JSON file (readable text).

    Parameters
    ----------
    data : dict
    path : Path

    Example
    -------
        save_json({"chained_error": 0.0476}, run_folder / "metrics.json")
    """
    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def save_training_log(rows, path):
    """
    Save one row per epoch as a CSV file (opens in Excel or Google Sheets).

    Parameters
    ----------
    rows : list of dict
        From train_tether()'s record["rows"].
    path : Path
    """
    if len(rows) == 0:
        return

    column_names = list(rows[0].keys())
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=column_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_number(value):
    """
    Short text for a number: 4 significant digits, or a dash for a missing value.

    Example
    -------
        format_number(0.047612)   ->  "0.04761"
        format_number(None)       ->  "—"
    """
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.4g}"


def make_summary(system, horizon_results, record, number_of_parameters, device_text, quick):
    """
    The plain-language summary of a training run.

    Parameters
    ----------
    system : System
    horizon_results : list of dict
        From test_horizons().
    record : dict
        From train_tether().
    number_of_parameters : int
    device_text : str
        For example "processor".
    quick : bool

    Returns
    -------
    str   (several lines of text)
    """
    training_settings = system.settings["training"]
    horizon_final = int(training_settings["horizon_final"])

    lines = []

    # Part 1: title
    if quick:
        lines.append(f"RESULT — {system.name}   (QUICK MODE: code check only — do not read the numbers)")
    else:
        lines.append(f"RESULT — {system.name}   (seed {training_settings['seed']}, {device_text})")
    lines.append("")

    # Part 2: the model and the training
    lines.append(f"Tether model: {number_of_parameters:,} parameters")
    lines.append(f"Progressive Horizon Training: chain length {training_settings['horizon_start']} -> "
                 f"{horizon_final} steps over {training_settings['horizon_growth_epochs']} epochs, "
                 f"{len(record['rows'])} epochs in total, {record['minutes']:.1f} minutes")
    lines.append(f"Best epoch (lowest validation loss): {record['best_epoch']}")
    if record["diverged"]:
        lines.append("WARNING: training blew up and stopped early.")
    lines.append("")

    # Part 3: the horizon table
    lines.append("Chained prediction on the test data (physical units, smaller is better):")
    lines.append("")
    lines.append(f"  {'Horizon':>8s}  {'Chained error':>14s}  {'Error at step 1':>16s}  "
                 f"{'Error at last step':>19s}  {'Windows':>8s}  Note")
    for result in horizon_results:
        if result["horizon"] > horizon_final:
            note = "longer than training"
        elif result["horizon"] == horizon_final:
            note = "same as training"
        else:
            note = ""
        if result["ran_away"]:
            note = note + "  RAN AWAY in " + str(result["windows_hit_clamp"]) + " windows"
        lines.append(f"  {result['horizon']:>8d}  {format_number(result['chained_error']):>14s}  "
                     f"{format_number(result['one_step_error']):>16s}  "
                     f"{format_number(result['final_step_error']):>19s}  {result['windows']:>8d}  {note}")
    lines.append("")
    lines.append("  Chained error = root-mean-square error averaged over every predicted step.")
    lines.append("")

    return "\n".join(lines)


def make_prediction_summary(system, horizon_results, number_of_parameters, model_path, device_text, quick):
    """
    The plain-language summary of a prediction-only run (--task predict: no training).

    Parameters
    ----------
    system : System
        With the settings saved with the model (and the current prediction block).
    horizon_results : list of dict
        From test_horizons().
    number_of_parameters : int
    model_path : str
        The model.pt that was tested.
    device_text : str
    quick : bool

    Returns
    -------
    str
    """
    training_settings = system.settings["training"]
    horizon_final = int(training_settings["horizon_final"])

    lines = []

    # Part 1: title
    if quick:
        lines.append(f"PREDICTION TEST — {system.name}   (QUICK MODE: code check only — do not read the numbers)")
    else:
        lines.append(f"PREDICTION TEST — {system.name}   (no training; {device_text})")
    lines.append("")

    # Part 2: which model
    lines.append(f"Tether model: {model_path}")
    lines.append(f"  {number_of_parameters:,} parameters, trained with chains up to {horizon_final} steps "
                 f"(seed {training_settings['seed']})")
    lines.append("")

    # Part 3: the horizon table (the same table as after training)
    lines.append("Chained prediction on the test data (physical units, smaller is better):")
    lines.append("")
    lines.append(f"  {'Horizon':>8s}  {'Chained error':>14s}  {'Error at step 1':>16s}  "
                 f"{'Error at last step':>19s}  {'Windows':>8s}  Note")
    for result in horizon_results:
        if result["horizon"] > horizon_final:
            note = "longer than training"
        elif result["horizon"] == horizon_final:
            note = "same as training"
        else:
            note = ""
        if result["ran_away"]:
            note = note + "  RAN AWAY in " + str(result["windows_hit_clamp"]) + " windows"
        lines.append(f"  {result['horizon']:>8d}  {format_number(result['chained_error']):>14s}  "
                     f"{format_number(result['one_step_error']):>16s}  "
                     f"{format_number(result['final_step_error']):>19s}  {result['windows']:>8d}  {note}")
    lines.append("")
    lines.append("  Chained error = root-mean-square error averaged over every predicted step.")
    lines.append("")

    return "\n".join(lines)


def save_summary(text, path):
    """
    Save the summary text as summary.md.

    Parameters
    ----------
    text : str
    path : Path
    """
    with open(path, "w") as file:
        file.write(text + "\n")
