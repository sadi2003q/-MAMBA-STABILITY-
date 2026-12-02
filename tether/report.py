"""
Write the results of a run: numbers, a short summary and the training log.

Files written into the run folder:
    metrics.json      every number
    train_log.csv     one row per epoch (training runs only)
    summary.md        the summary as a Markdown table (looks good on GitHub and in VS Code)

The SAME summary is shown on the screen as a box table, by show_summary().

A summary is built in two steps:
    1. ..._summary_parts(...)   decides WHAT to say: a title, a few info lines, a table, notes
    2. screen_text(parts) / markdown_text(parts)   decides HOW it looks (screen box or Markdown)
"""

import csv
import json
import math

from tether.console import draw_table, short_path


# ==========================================================================================================
# Saving files
# ==========================================================================================================
def save_json(data, path):
    """
    Save a dictionary as a JSON file (readable text).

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


def save_summary(text, path):
    """Save the Markdown summary as summary.md."""
    with open(path, "w") as file:
        file.write(text + "\n")


# ==========================================================================================================
# Small text helpers
# ==========================================================================================================
def format_number(value, digits=4):
    """
    Short text for a number: `digits` significant digits, or a dash for a missing value.

    Example
    -------
        format_number(0.047612)   ->  "0.04761"
        format_number(None)       ->  "—"
    """
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}g}"


# ==========================================================================================================
# Turning summary parts into text
# ==========================================================================================================
def screen_text(parts, run_folder):
    """
    The summary as it is shown on the screen: info lines, a box table, notes, and where the files are.

    Parameters
    ----------
    parts : dict
        "title" (str), "info" (list of str), "headers" (list of str), "rows" (list of lists of str),
        "left_aligned" (list of int), "notes" (list of str)
    run_folder : Path

    Returns
    -------
    str
    """
    lines = []
    lines.append("")
    lines.append("  " + parts["title"])
    for info_line in parts["info"]:
        lines.append("  " + info_line)
    lines.append("")

    for table_line in draw_table(parts["headers"], parts["rows"], parts["left_aligned"]):
        lines.append("  " + table_line)

    for note in parts["notes"]:
        lines.append("  " + note)
    lines.append("")
    lines.append(f"  Saved in: {short_path(run_folder)}")
    lines.append("")

    return "\n".join(lines)


def markdown_text(parts):
    """
    The summary as Markdown, for summary.md.

    Parameters
    ----------
    parts : dict   (see screen_text)

    Returns
    -------
    str
    """
    lines = []
    lines.append("## " + parts["title"])
    lines.append("")
    for info_line in parts["info"]:
        lines.append("- " + info_line)
    lines.append("")

    # Step 1: the header row and the line under it (":" on the right side = right-aligned column)
    header_cells = []
    divider_cells = []
    for column in range(len(parts["headers"])):
        header_cells.append(parts["headers"][column])
        if column in parts["left_aligned"]:
            divider_cells.append("---")
        else:
            divider_cells.append("---:")
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("| " + " | ".join(divider_cells) + " |")

    # Step 2: the rows
    for row in parts["rows"]:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    for note in parts["notes"]:
        lines.append(note)
        lines.append("")

    return "\n".join(lines)


def show_summary(parts, run_folder, log):
    """
    Show the summary on the screen, save it in the log file, and write summary.md.

    Parameters
    ----------
    parts : dict
    run_folder : Path
    log : ConsoleLog
    """
    log.say(screen_text(parts, run_folder))
    save_summary(markdown_text(parts), run_folder / "summary.md")


# ==========================================================================================================
# The horizon table (used after training and by --task predict)
# ==========================================================================================================
def horizon_table(horizon_results, horizon_final):
    """
    Headers and rows of the horizon table.

    Parameters
    ----------
    horizon_results : list of dict
        From test_horizons().
    horizon_final : int
        The longest chain used in training.

    Returns
    -------
    headers : list of str
    rows : list of lists of str
    """
    headers = ["Steps ahead", "Chained error", "Error at step 1", "Error at last step", "Note"]

    rows = []
    for result in horizon_results:
        # the note column
        if result["horizon"] > horizon_final:
            note = "beyond training"
        elif result["horizon"] == horizon_final:
            note = "trained horizon"
        else:
            note = ""
        if result["ran_away"]:
            note = note + f" (ran away in {result['windows_hit_clamp']} windows)"

        row = []
        row.append(str(result["horizon"]))
        row.append(format_number(result["chained_error"]))
        row.append(format_number(result["one_step_error"]))
        row.append(format_number(result["final_step_error"]))
        row.append(note.strip())
        rows.append(row)

    return headers, rows


def horizon_notes(horizon_results):
    """The notes printed under the horizon table."""
    number_of_windows = horizon_results[0]["windows"]
    notes = []
    notes.append(f"Root-mean-square error in physical units, on test data never used in training "
                 f"(about {number_of_windows:,} windows per row).")
    notes.append("Chained error = averaged over every predicted step.")
    return notes


def training_summary_parts(system, horizon_results, record, number_of_parameters, device_text, quick):
    """
    What to say after a training run.

    Parameters
    ----------
    system : System
    horizon_results : list of dict
    record : dict
        From train_tether().
    number_of_parameters : int
    device_text : str
    quick : bool

    Returns
    -------
    dict   (see screen_text)
    """
    training_settings = system.settings["training"]
    horizon_final = int(training_settings["horizon_final"])

    # Part 1: title and info lines
    title = f"Tether on {system.name}  ·  seed {training_settings['seed']}  ·  {device_text}"
    if quick:
        title = title + "  ·  QUICK MODE (code check only, do not read the numbers)"

    info = []
    info.append(f"{number_of_parameters:,} parameters  ·  chains grew {training_settings['horizon_start']} → "
                f"{horizon_final} steps  ·  best epoch {record['best_epoch']} of {len(record['rows'])}  ·  "
                f"{record['minutes']:.1f} min")
    if record["diverged"]:
        info.append("WARNING: training blew up and stopped early")

    # Part 2: the table and the notes
    headers, rows = horizon_table(horizon_results, horizon_final)
    notes = horizon_notes(horizon_results)

    parts = {}
    parts["title"] = title
    parts["info"] = info
    parts["headers"] = headers
    parts["rows"] = rows
    parts["left_aligned"] = [4]
    parts["notes"] = notes
    return parts


def prediction_summary_parts(system, horizon_results, number_of_parameters, model_path, device_text, quick,
                             test_data_text):
    """
    What to say after a prediction-only run (--task predict: no training).

    Parameters
    ----------
    system : System
        With the settings saved with the model (and the current prediction block).
    horizon_results : list of dict
    number_of_parameters : int
    model_path : Path
    device_text : str
    quick : bool
    test_data_text : str
        Which test data was used (from describe_test_data()).

    Returns
    -------
    dict   (see screen_text)
    """
    training_settings = system.settings["training"]
    horizon_final = int(training_settings["horizon_final"])

    title = f"Tether prediction test on {system.name}  ·  no training  ·  {device_text}"
    if quick:
        title = title + "  ·  QUICK MODE (code check only, do not read the numbers)"

    info = []
    info.append(f"Model: {short_path(model_path)}")
    info.append(f"{number_of_parameters:,} parameters  ·  trained with chains up to {horizon_final} steps  ·  "
                f"seed {training_settings['seed']}")
    info.append(test_data_text)

    headers, rows = horizon_table(horizon_results, horizon_final)
    notes = horizon_notes(horizon_results)

    parts = {}
    parts["title"] = title
    parts["info"] = info
    parts["headers"] = headers
    parts["rows"] = rows
    parts["left_aligned"] = [4]
    parts["notes"] = notes
    return parts
