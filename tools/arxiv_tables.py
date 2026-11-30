"""Collect every seed-0 result of the arXiv version into one place: a readable summary and one CSV file per table.

It only READS files that the experiments already wrote (results.csv, metrics.json). It trains nothing.

python tools/arxiv_tables.py

Options:
    --quick yes        read the "_quick" folders written by a code-check run (numbers mean nothing)
    --output-root PATH where outputs/ lives (default: the repository's outputs/)

Written:
    outputs/arxiv_seed0/summary.md                 all tables, in plain language
    outputs/arxiv_seed0/table1_prediction.csv      every model, one-step / 10-step / 50-step error
    outputs/arxiv_seed0/table2_width.csv           with versus without memory at three widths
    outputs/arxiv_seed0/table3_ablations.csv       one piece removed at a time from our predictor
    outputs/arxiv_seed0/table4_certificate.csv     stability guarantee on versus removed
    outputs/arxiv_seed0/table5_free_run.csv        long free run with zero push (oscillation size and period)
    outputs/arxiv_seed0/table6_control.csv         closed-loop control: bring the oscillator to rest
    outputs/arxiv_seed0/table7_diagnosis.csv       how the chained errors build up

A missing experiment is shown as "not run" instead of stopping the program.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.cli import add_yes_no  # noqa: E402
from src.utils.config import REPO_ROOT  # noqa: E402


# ==========================================================================================================
# Which experiment and arm gives each row of each table
# ==========================================================================================================

# Table 1: the main prediction table. (label shown in the paper, experiment folder, arm name)
PREDICTION_ROWS = [
    ("Memory-removed predictor (ours)", "exp04_memory_removed", "chain_mamba_no_memory"),
    ("Chain-Mamba (memory kept) + anchor + new training", "exp04_memory_removed", "chain_mamba_recipe"),
    ("Gated recurrent unit + anchor + new training", "exp03c_gru_anchor", "gru_anchor_recipe"),
    ("Long Short-Term Memory network + anchor + new training", "exp03b_fair_readout", "lstm_anchor_recipe"),
    ("Multilayer perceptron + anchor + new training", "exp03d_mlp_anchor", "mlp_anchor_recipe"),
    ("Original Mamba + anchor + new training", "exp03b_fair_readout", "full_mamba_anchor_recipe"),
    ("Long Short-Term Memory network + new training (no anchor)", "exp03b_fair_readout", "lstm_recipe"),
    ("Original Mamba + new training (no anchor)", "exp03_chain_mamba", "full_mamba_recipe"),
    ("Chain-Mamba (memory kept), old training", "exp03_chain_mamba", "chain_mamba_old_recipe"),
    ("Original Mamba, old training (reference only)", "exp01d_certificate_ablation_confirm", "certified_chained"),
    ("Long Short-Term Memory network, old training", "exp01d_certificate_ablation_confirm", "lstm_chained"),
]

# Table 2: width sweep. (width, arm without memory, arm with memory) — all in exp04
WIDTH_ROWS = [
    (44, "chain_mamba_no_memory", "chain_mamba_wide"),
    (88, "no_memory_88", "with_memory_88"),
    (176, "no_memory_176", "with_memory_176"),
]

# Table 3: ablations of our predictor — all in exp05; the first arm is the full model
ABLATION_ROWS = [
    ("Everything on (full model, full recipe)", "no_memory_full"),
    ("Without the state anchor", "no_anchor"),
    ("Without the output scaling", "no_output_scaling"),
    ("Without the 5 -> 50 step schedule", "no_horizon_schedule"),
    ("Without the extra one-step loss", "no_one_step_loss"),
    ("40 training rounds instead of 80", "half_training_rounds"),
    ("Old training (whole recipe removed)", "old_training"),
]

# Table 4: stability guarantee on versus removed. (label, experiment, arm with guarantee, arm without)
CERTIFICATE_ROWS = [
    ("Original Mamba, teacher forcing", "exp01d_certificate_ablation_confirm", "certified_teacher", "free_sign_teacher"),
    ("Original Mamba, chained training", "exp01d_certificate_ablation_confirm", "certified_chained", "free_sign_chained"),
    ("Original Mamba, direct multi-step", "exp01d_certificate_ablation_confirm", "certified_direct", "free_sign_direct"),
    ("Chain-Mamba memory margin, new training", "exp03_chain_mamba", "chain_mamba_recipe", "chain_mamba_no_margin"),
]

# Table 6: closed-loop control. (label, folder holding metrics.json, without the "_quick" ending)
#   "ours" folders are written by tools/run_mpc.py into outputs/<config name>
#   rival folders are written into outputs/arxiv_control_rivals/<rival>/<config name>
CONTROL_OURS = [
    ("Ours, step 1 (Adam solver, 50 rounds)", "mpc01_stabilise"),
    ("Ours, step 1b (faster solver)", "mpc01b_faster_solver"),
    ("Ours, step 1c (faster solver + offset-free)", "mpc01c_offset_free"),
]
CONTROL_RIVALS = [
    ("Chain-Mamba (memory kept)", "chain_mamba_with_memory"),
    ("Gated recurrent unit + anchor", "gru"),
    ("Long Short-Term Memory network + anchor", "lstm"),
    ("Multilayer perceptron + anchor", "mlp"),
    ("Original Mamba + anchor", "full_mamba"),
]


# ==========================================================================================================
# Small helpers
# ==========================================================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Collect all seed-0 results of the arXiv version.")
    add_yes_no(parser, "--quick", False, "read the _quick folders of a code-check run")
    parser.add_argument("--output-root", default=None, help="where outputs/ lives (default: repository outputs/)")
    return parser.parse_args()


def to_number(text):
    """Turn a CSV cell into a float. Empty or unreadable cells become None."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    text = str(text).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def is_true(text) -> bool:
    """CSV cells hold True/False as text."""
    return str(text).strip().lower() in ("true", "1", "yes")


def show(value, digits: int = 4) -> str:
    """A number for the summary table; a dash when it is missing."""
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}g}"


def show_percent(value) -> str:
    if value is None:
        return "—"
    return f"{value:+.0f}%"


def percent_change(new_value, reference_value):
    """(new - reference) / reference, in percent. None if either is missing."""
    if new_value is None or reference_value is None:
        return None
    if reference_value == 0:
        return None
    return (new_value - reference_value) / reference_value * 100.0


def word_for(percent) -> str:
    """The same words as the experiment summaries (CLAUDE.md, Section 10). Smaller error is better."""
    if percent is None:
        return ""
    size = abs(percent)
    if size <= 10:
        return "about the same"
    if size <= 20:
        if percent < 0:
            return "slightly better"
        return "slightly worse"
    if percent < 0:
        return "clearly better (on this seed)"
    return "clearly worse (on this seed)"


def markdown_table(header: list, rows: list) -> list:
    """Lines of a plain Markdown table."""
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        cells = []
        for cell in row:
            cells.append(str(cell))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


# ==========================================================================================================
# Reading the experiment files
# ==========================================================================================================
class ResultReader:
    """Reads outputs/<experiment>/results.csv once and hands out the seed-0 row of any arm."""

    def __init__(self, outputs_folder: Path, suffix: str):
        self.outputs_folder = outputs_folder
        self.suffix = suffix                 # "" for real runs, "_quick" for a code check
        self.cache = {}                      # experiment name -> {arm name: row}

    def row(self, experiment: str, arm: str, seed: int = 0):
        # Step 1: read the experiment's results.csv the first time it is asked for
        if experiment not in self.cache:
            self.cache[experiment] = self._read(experiment, seed)

        # Step 2: the row of this arm, or None if it has not been run
        rows_of_experiment = self.cache[experiment]
        return rows_of_experiment.get(arm)

    def _read(self, experiment: str, seed: int) -> dict:
        path = self.outputs_folder / (experiment + self.suffix) / "results.csv"
        if not path.exists():
            return {}
        rows_by_arm = {}
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if int(float(row["seed"])) != seed:
                    continue
                # if an arm was run twice, the later row wins
                rows_by_arm[row["arm"]] = row
        return rows_by_arm


def read_json(path: Path):
    if not path.exists():
        return None
    with open(path) as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def error_numbers(row):
    """The error numbers of one results.csv row. A run that blew up has no error numbers."""
    numbers = {"parameters": None, "one_step": None, "at_10": None, "average_50": None, "at_50": None,
               "minutes": None, "blew_up": None}
    if row is None:
        return numbers
    numbers["parameters"] = to_number(row.get("parameters"))
    numbers["minutes"] = to_number(row.get("train_minutes"))
    numbers["blew_up"] = is_true(row.get("diverged"))
    if numbers["blew_up"]:
        return numbers
    numbers["one_step"] = to_number(row.get("one_step_rmse"))
    numbers["at_10"] = to_number(row.get("error_at_10"))
    numbers["average_50"] = to_number(row.get("rollout_rmse"))
    numbers["at_50"] = to_number(row.get("error_at_50"))
    return numbers


def blew_up_text(numbers) -> str:
    if numbers["blew_up"] is None:
        return "not run"
    if numbers["blew_up"]:
        return "yes"
    return "no"


# ==========================================================================================================
# The tables
# ==========================================================================================================
def table1_prediction(reader: ResultReader, out: Path) -> list:
    """Every model: one-step, 10-step and 50-step chained error; percent against ours."""
    # Step 1: our predictor's 50-step error, the reference for the percent column
    ours = error_numbers(reader.row("exp04_memory_removed", "chain_mamba_no_memory"))
    ours_error = ours["average_50"]

    # Step 2: one row per model
    header = ["Model", "Parameters", "Next-step error", "Error at step 10", "50-step error (average)",
              "Error at step 50", "Against ours", "Training minutes", "Blew up?"]
    csv_header = ["model", "experiment", "arm", "parameters", "one_step_rmse", "error_at_10", "rollout_rmse",
                  "error_at_50", "percent_vs_ours", "train_minutes", "diverged"]
    table_rows = []
    csv_rows = []
    for label, experiment, arm in PREDICTION_ROWS:
        numbers = error_numbers(reader.row(experiment, arm))
        percent = percent_change(numbers["average_50"], ours_error)
        if arm == "chain_mamba_no_memory":
            percent_text = "reference"
        else:
            percent_text = show_percent(percent)
        table_rows.append([label, show(numbers["parameters"], 6), show(numbers["one_step"]), show(numbers["at_10"]),
                           show(numbers["average_50"]), show(numbers["at_50"]), percent_text,
                           show(numbers["minutes"], 3), blew_up_text(numbers)])
        csv_rows.append([label, experiment, arm, numbers["parameters"], numbers["one_step"], numbers["at_10"],
                         numbers["average_50"], numbers["at_50"], percent, numbers["minutes"], numbers["blew_up"]])
    write_csv(out / "table1_prediction.csv", csv_header, csv_rows)

    # Step 3: text for the summary
    lines = ["## Table 1 — Prediction: every model on the Van der Pol oscillator",
             "",
             "Errors are root-mean-square errors in normalised units (smaller is better). \"50-step error\" is the",
             "average over the 50 chained-prediction steps (the number every experiment summary uses).",
             "\"Against ours\" = how much larger the 50-step error is than our memory-removed predictor's.",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def table2_width(reader: ResultReader, out: Path) -> list:
    """With versus without memory at the same width of the gated layers."""
    header = ["Width of gated layers", "Without memory: parameters", "Without memory: 50-step error",
              "With memory: parameters", "With memory: 50-step error", "Without against with"]
    csv_header = ["width", "no_memory_arm", "no_memory_parameters", "no_memory_rollout_rmse",
                  "with_memory_arm", "with_memory_parameters", "with_memory_rollout_rmse", "percent_no_vs_with"]
    table_rows = []
    csv_rows = []
    for width, arm_without, arm_with in WIDTH_ROWS:
        without = error_numbers(reader.row("exp04_memory_removed", arm_without))
        with_memory = error_numbers(reader.row("exp04_memory_removed", arm_with))
        percent = percent_change(without["average_50"], with_memory["average_50"])
        table_rows.append([width, show(without["parameters"], 6), show(without["average_50"]),
                           show(with_memory["parameters"], 6), show(with_memory["average_50"]),
                           f"{show_percent(percent)} {word_for(percent)}"])
        csv_rows.append([width, arm_without, without["parameters"], without["average_50"],
                         arm_with, with_memory["parameters"], with_memory["average_50"], percent])
    write_csv(out / "table2_width.csv", csv_header, csv_rows)

    lines = ["## Table 2 — Does removing the memory help at every size?",
             "",
             "Same gated layers, same training; the only difference is whether the Mamba memory is there.",
             "The memory adds parameters, so at the same width the model WITH memory is the larger one.",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def table3_ablations(reader: ResultReader, out: Path) -> list:
    """One piece removed at a time from our predictor (exp05)."""
    full = error_numbers(reader.row("exp05_memory_removed_ablations", "no_memory_full"))
    header = ["What was changed", "Parameters", "Next-step error", "50-step error", "Against the full model",
              "Blew up?"]
    csv_header = ["change", "arm", "parameters", "one_step_rmse", "rollout_rmse", "percent_vs_full", "diverged"]
    table_rows = []
    csv_rows = []
    for label, arm in ABLATION_ROWS:
        numbers = error_numbers(reader.row("exp05_memory_removed_ablations", arm))
        percent = percent_change(numbers["average_50"], full["average_50"])
        if arm == "no_memory_full":
            percent_text = "reference"
        else:
            percent_text = f"{show_percent(percent)} {word_for(percent)}"
        table_rows.append([label, show(numbers["parameters"], 6), show(numbers["one_step"]),
                           show(numbers["average_50"]), percent_text, blew_up_text(numbers)])
        csv_rows.append([label, arm, numbers["parameters"], numbers["one_step"], numbers["average_50"], percent,
                         numbers["blew_up"]])
    write_csv(out / "table3_ablations.csv", csv_header, csv_rows)

    lines = ["## Table 3 — Ablations: remove one piece at a time from our predictor",
             "",
             "\"Plain layers instead of gated layers\" is the multilayer perceptron row of Table 1.",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def table4_certificate(reader: ResultReader, out: Path) -> list:
    """Stability guarantee on versus removed (and the memory margin on versus off)."""
    header = ["Model and training", "Guarantee on: 50-step error", "Guarantee removed: 50-step error",
              "Removed against on", "Decay turned positive (removed arm)"]
    csv_header = ["comparison", "experiment", "on_arm", "on_rollout_rmse", "off_arm", "off_rollout_rmse",
                  "percent_off_vs_on", "fraction_decay_positive_off"]
    table_rows = []
    csv_rows = []
    for label, experiment, arm_on, arm_off in CERTIFICATE_ROWS:
        row_on = reader.row(experiment, arm_on)
        row_off = reader.row(experiment, arm_off)
        on = error_numbers(row_on)
        off = error_numbers(row_off)
        percent = percent_change(off["average_50"], on["average_50"])
        positive_share = None
        if row_off is not None:
            positive_share = to_number(row_off.get("fraction_decay_positive"))
        if positive_share is None:
            positive_text = "—"
        else:
            positive_text = f"{positive_share * 100:.0f}%"
        table_rows.append([label, show(on["average_50"]), show(off["average_50"]),
                           f"{show_percent(percent)} {word_for(percent)}", positive_text])
        csv_rows.append([label, experiment, arm_on, on["average_50"], arm_off, off["average_50"], percent,
                         positive_share])
    write_csv(out / "table4_certificate.csv", csv_header, csv_rows)

    lines = ["## Table 4 — Does the stability guarantee protect the predictions?",
             "",
             "Within ±10% = about the same. The last row removes Chain-Mamba's memory margin (its stronger guarantee).",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def table5_free_run(reader: ResultReader, out: Path) -> list:
    """Long free run with zero push: does the model keep the oscillation's size and timing?"""
    header = ["Model", "Oscillation size error", "Oscillation period error", "Free-run status"]
    csv_header = ["model", "experiment", "arm", "limit_cycle_amplitude_error", "limit_cycle_period_error",
                  "limit_cycle_status"]
    table_rows = []
    csv_rows = []
    for label, experiment, arm in PREDICTION_ROWS:
        row = reader.row(experiment, arm)
        if row is None:
            table_rows.append([label, "—", "—", "not run"])
            csv_rows.append([label, experiment, arm, None, None, None])
            continue
        size_error = to_number(row.get("limit_cycle_amplitude_error"))
        period_error = to_number(row.get("limit_cycle_period_error"))
        status = row.get("limit_cycle_status", "")
        if size_error is None:
            size_text = "—"
        else:
            size_text = f"{size_error * 100:.1f}%"
        if period_error is None:
            period_text = "—"
        else:
            period_text = f"{period_error * 100:.1f}%"
        table_rows.append([label, size_text, period_text, status])
        csv_rows.append([label, experiment, arm, size_error, period_error, status])
    write_csv(out / "table5_free_run.csv", csv_header, csv_rows)

    lines = ["## Table 5 — Long free run (1,000 steps, zero push)",
             "",
             "How far the model's own oscillation is from the true one in size and in period (smaller is better).",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def control_row(label: str, metrics, which: str = "learned_model_mpc") -> tuple:
    """One table row from a run_mpc.py metrics.json."""
    empty_csv_row = [label, None, None, None, None, None, None, None, None]     # 9 columns, like csv_header
    if metrics is None:
        return [label, "not run", "—", "—", "—", "—", "—"], empty_csv_row
    controller = metrics["per_controller"].get(which)
    if controller is None:
        return [label, "—", "—", "—", "—", "—", "—"], empty_csv_row

    at_rest_text = f"{controller['at_rest']}/{controller['starts']}"
    planning_ms = to_number(controller.get("median_planning_seconds"))
    if planning_ms is not None:
        planning_ms = planning_ms * 1000.0

    prediction_error = None
    if which == "learned_model_mpc":
        prediction_error = to_number(metrics.get("predictor_check", {}).get("learned_last_step"))

    table_row = [label, at_rest_text, show(to_number(controller.get("median_position_error"))),
                 show(to_number(controller.get("median_settle_time")), 3),
                 show(to_number(controller.get("median_push_energy"))),
                 show(planning_ms, 3), show(prediction_error)]
    csv_row = [label, controller["at_rest"], controller["starts"], controller.get("blew_up"),
               to_number(controller.get("median_position_error")), to_number(controller.get("median_settle_time")),
               to_number(controller.get("median_push_energy")), planning_ms, prediction_error]
    return table_row, csv_row


def table6_control(outputs_folder: Path, suffix: str, out: Path) -> list:
    """Closed-loop control: bring the oscillator to rest from 100 starts."""
    header = ["Controller (model used for planning)", "Starts at rest", "Position error (median)",
              "Settle time, s (median)", "Push energy (median)", "Planning time per step, ms",
              "Predictor error after 10 steps"]
    csv_header = ["controller", "at_rest", "starts", "blew_up", "median_position_error", "median_settle_time",
                  "median_push_energy", "median_planning_ms", "predictor_error_10_steps"]
    table_rows = []
    csv_rows = []

    # Step 1: the true-equations controller and no control, from our step-1c run (same starts for every run)
    ours_1c = read_json(outputs_folder / ("mpc01c_offset_free" + suffix) / "metrics.json")
    for label, which in [("True equations (best possible)", "perfect_model_mpc"), ("No control", "no_control")]:
        table_row, csv_row = control_row(label, ours_1c, which)
        table_row[-1] = "—"
        table_rows.append(table_row)
        csv_rows.append(csv_row)

    # Step 2: our predictor, steps 1, 1b and 1c (1b and 1c were added after earlier results: disclose)
    for label, folder in CONTROL_OURS:
        metrics = read_json(outputs_folder / (folder + suffix) / "metrics.json")
        table_row, csv_row = control_row(label, metrics)
        table_rows.append(table_row)
        csv_rows.append(csv_row)

    # Step 3: the rivals, all with the step-1c settings (faster solver + offset-free)
    for label, rival in CONTROL_RIVALS:
        folder = outputs_folder / ("arxiv_control_rivals" + suffix) / rival / ("mpc01c_offset_free" + suffix)
        metrics = read_json(folder / "metrics.json")
        table_row, csv_row = control_row(label + ", step-1c settings", metrics)
        table_rows.append(table_row)
        csv_rows.append(csv_row)

    write_csv(out / "table6_control.csv", csv_header, csv_rows)

    lines = ["## Table 6 — Closed-loop control: bring the oscillator to rest (100 starts, 10 seconds)",
             "",
             "Model predictive control with horizon 10 (Cevaal et al.'s stabilisation settings). Position error = summed",
             "squared distance from 0 over the run (smaller is better); the planning limit is 100 ms (the sampling time).",
             "Models with memory start every plan with an empty memory, as Cevaal et al. do (disclose in the paper).",
             "Steps 1b and 1c were added after the step-1 result (disclose in the paper).",
             ""]
    lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


def table7_diagnosis(outputs_folder: Path, suffix: str, out: Path) -> list:
    """How the chained errors build up (arxiv_diagnosis and arxiv_followup)."""
    diagnosis_rows = read_csv_rows(outputs_folder / ("arxiv_diagnosis" + suffix) / "results.csv")
    followup_rows = read_csv_rows(outputs_folder / ("arxiv_followup" + suffix) / "results.csv")

    # Step 1: index the follow-up rows by run, so both files can be joined
    followup_by_run = {}
    for row in followup_rows:
        followup_by_run[row["run"]] = row

    header = ["Model (run folder)", "Timing share of error", "Feedback ratio", "Shape push vs true",
              "Adding-up factor", "Step-to-step correlation"]
    csv_header = ["run", "family", "q1_timing_share_median", "q2_ratio_to_added_up", "q4_shape_push_ratio",
                  "accumulation_total", "correlation_gap1"]
    table_rows = []
    csv_rows = []
    for row in diagnosis_rows:
        run = row["run"]
        follow = followup_by_run.get(run, {})
        timing = to_number(row.get("q1_timing_share_median"))
        feedback = to_number(row.get("q2_ratio_to_added_up"))
        shape_push = to_number(row.get("q4_shape_push_ratio"))
        adding_up = to_number(follow.get("accumulation_total"))
        correlation = to_number(follow.get("correlation_gap1"))
        name = row.get("family", "") or "(failed: see the log file)"
        table_rows.append([f"{name} ({run})", show(timing, 3), show(feedback, 3), show(shape_push, 3),
                           show(adding_up, 3), show(correlation, 3)])
        csv_rows.append([run, row.get("family", ""), timing, feedback, shape_push, adding_up, correlation])
    write_csv(out / "table7_diagnosis.csv", csv_header, csv_rows)

    lines = ["## Table 7 — How the chained errors build up",
             "",
             "Timing share: part of the error that is being ahead/behind on the right path (0.60 or more = timing-dominated).",
             "Feedback ratio: chained error / one-step mistakes simply added up (above 1.5 = feedback amplifies them).",
             "Adding-up factor: about 5.0 = unrelated mistakes, about 29 = the same mistake every step, below 5.0 = they cancel.",
             "Step-to-step correlation: negative = the next mistake partly undoes the last one (good).",
             ""]
    if not table_rows:
        lines.append("Not run (the diagnosis is skipped in quick mode).")
    else:
        lines += markdown_table(header, table_rows)
    lines.append("")
    return lines


# ==========================================================================================================
# Main
# ==========================================================================================================
def main():
    args = parse_args()

    # Step 1: where to read from and where to write
    if args.output_root is None:
        outputs_folder = REPO_ROOT / "outputs"
    else:
        outputs_folder = Path(args.output_root)
    if args.quick:
        suffix = "_quick"
    else:
        suffix = ""
    out = outputs_folder / ("arxiv_seed0" + suffix)
    out.mkdir(parents=True, exist_ok=True)

    reader = ResultReader(outputs_folder, suffix)

    # Step 2: build every table (each one also writes its own CSV file)
    lines = []
    title = "# arXiv version — all results, seed 0 (direction only), processor"
    if args.quick:
        title = title + " — QUICK MODE: code check only, do not interpret"
    lines.append(title)
    lines.append("")
    lines.append("One seed only: every difference below is a direction, not a proven result.")
    lines.append("All models were trained and tested on the same machine with the same data (Van der Pol, mu = 1).")
    lines.append("")
    lines += table1_prediction(reader, out)
    lines += table2_width(reader, out)
    lines += table3_ablations(reader, out)
    lines += table4_certificate(reader, out)
    lines += table5_free_run(reader, out)
    lines += table6_control(outputs_folder, suffix, out)
    lines += table7_diagnosis(outputs_folder, suffix, out)

    # Step 3: where the mathematical checks are
    lines.append("## Mathematical checks")
    lines.append("")
    lines.append("a01 (the guarantee does not bound chained error), a02 (the true system stretches errors),")
    lines.append("a03, a05, a06 (the anchor's linear share): printed output in outputs/arxiv_seed0_logs/, files in")
    lines.append("outputs/analysis/.")
    lines.append("")

    # Step 4: save and print
    summary_path = out / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved: {summary_path} (and one CSV file per table in the same folder)")


if __name__ == "__main__":
    main()
