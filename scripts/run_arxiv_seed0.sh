#!/usr/bin/env bash
# ==========================================================================================================
# Every test of the arXiv version, seed 0, in ONE command (home Ubuntu machine, processor only).
#
#   bash scripts/run_arxiv_seed0.sh
#
# Code check first (tiny data, 2 training rounds, about 15-25 minutes; the numbers mean nothing):
#
#   QUICK=yes bash scripts/run_arxiv_seed0.sh
#
# What it runs, in order:
#   Part A  mathematical checks a01, a02, a03, a05, a06                       (about a minute)
#   Part B  architecture checks for every experiment                          (about a minute)
#   Part C  training, seed 0, processor:                                       (about 4-6 hours in total)
#             exp01d  stability guarantee on / removed, original Mamba, 9 arms
#             exp03   Chain-Mamba, old training, memory margin, Mamba + new training, 5 arms
#             exp03b  Long Short-Term Memory network and original Mamba with the anchor, 3 arms
#             exp03c  gated recurrent unit with the anchor
#             exp03d  multilayer perceptron with the anchor
#             exp04   memory removed + width sweep, 7 arms
#             exp05   ablations of the memory-removed predictor, 7 arms (new)
#   Part D  diagnosis: how the chained errors build up, on the trained models  (about 15-30 minutes)
#   Part E  closed-loop control: our predictor (steps 1, 1b, 1c) and 5 rivals  (about 30-60 minutes)
#   Part F  one summary with every table: outputs/arxiv_seed0/summary.md
#
# Training resumes by default: if the machine stops, run the same command again and finished runs are skipped.
# If one step fails, the script writes it down, carries on, and lists every failed step at the end.
# Everything printed is also saved in outputs/arxiv_seed0_logs/ (one log file per step).
# ==========================================================================================================

# Do NOT stop at the first failure (each step's success or failure is recorded instead)
set -u

# ----------------------------------------------------------------------------------------------------------
# Step 0: settings
# ----------------------------------------------------------------------------------------------------------

# The repository folder = the folder above this script. Every command runs from there.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEED=0
DEVICE=cpu                     # processor only, so every number comes from the same kind of machine

# QUICK=yes -> code check only. Output folders then end in "_quick" and nothing is mixed with the real runs.
QUICK="${QUICK:-no}"
if [ "$QUICK" = "yes" ]; then
    QUICK_OPTION="yes"
    SUFFIX="_quick"
else
    QUICK_OPTION="no"
    SUFFIX=""
fi

LOG_FOLDER="$ROOT/outputs/arxiv_seed0_logs$SUFFIX"
mkdir -p "$LOG_FOLDER"

# Lists of finished and failed steps, printed at the end
PASSED_STEPS=()
FAILED_STEPS=()
STEP_NUMBER=0
START_SECONDS=$(date +%s)

# ----------------------------------------------------------------------------------------------------------
# run_step "title" command ...
#   prints a header, runs the command, copies everything it prints into a log file,
#   and records whether it worked
# ----------------------------------------------------------------------------------------------------------
run_step() {
    local title="$1"
    shift

    STEP_NUMBER=$((STEP_NUMBER + 1))
    local log_file="$LOG_FOLDER/step$(printf '%02d' "$STEP_NUMBER").log"

    echo ""
    echo "=================================================================================="
    echo "Step $STEP_NUMBER: $title"
    echo "  started $(date '+%H:%M:%S')   log: $log_file"
    echo "=================================================================================="

    # Run the command; "tee" shows the output AND saves it. PIPESTATUS[0] is the command's own exit code.
    "$@" 2>&1 | tee "$log_file"
    local exit_code=${PIPESTATUS[0]}

    if [ "$exit_code" -eq 0 ]; then
        PASSED_STEPS+=("Step $STEP_NUMBER: $title")
    else
        FAILED_STEPS+=("Step $STEP_NUMBER: $title (exit code $exit_code, log: $log_file)")
        echo "!!! Step $STEP_NUMBER failed. The script carries on with the next step."
    fi
}

# train_experiment <experiment name> [arm names ...]
#   trains seed 0 of one experiment on the processor (all arms, or only the arms given)
train_experiment() {
    local name="$1"
    shift

    local command=(python "$ROOT/train.py"
                   --config "$ROOT/configs/experiments/$name.yaml"
                   --seed "$SEED"
                   --device "$DEVICE"
                   --quick "$QUICK_OPTION"
                   --ask-first no)

    # only some arms?
    if [ "$#" -gt 0 ]; then
        command+=(--arms "$@")
    fi

    run_step "train $name" "${command[@]}"
}

# control_rival <short name> <experiment name> <arm name>
#   closed-loop control with the step-1c settings, planning with a rival's trained model
control_rival() {
    local short_name="$1"
    local experiment="$2"
    local arm="$3"
    local checkpoint="$ROOT/outputs/$experiment$SUFFIX/runs/${arm}_seed$SEED/checkpoint.pt"

    run_step "closed-loop control with $short_name (step-1c settings)" \
        python "$ROOT/tools/run_mpc.py" \
            --config "$ROOT/configs/control/mpc01c_offset_free.yaml" \
            --checkpoint "$checkpoint" \
            --device "$DEVICE" \
            --quick "$QUICK_OPTION" \
            --output-root "$ROOT/outputs/arxiv_control_rivals$SUFFIX/$short_name"
}

echo "arXiv version — every test, seed $SEED, device $DEVICE, quick mode: $QUICK"
echo "Repository: $ROOT"
if [ "$QUICK" = "yes" ]; then
    echo "QUICK MODE: code check only. Do not interpret any number from this run."
fi

# ----------------------------------------------------------------------------------------------------------
# Part A: mathematical checks (no training, seconds each)
# ----------------------------------------------------------------------------------------------------------
run_step "math check a01: the guarantee does not bound chained error" \
    python "$ROOT/analysis/a01_augmented_jacobian_counterexample.py"
run_step "math check a02: the true Van der Pol step stretches errors" \
    python "$ROOT/analysis/a02_vanderpol_jacobian_along_orbit.py"
run_step "math check a03: the guarantee places no constraint on the clock" \
    python "$ROOT/analysis/a03_certificate_places_no_constraint.py"
run_step "math check a05: memory margin and the memory leak" \
    python "$ROOT/analysis/a05_memory_margin_leak.py"
run_step "math check a06: how much of each step the anchor can carry" \
    python "$ROOT/analysis/a06_anchor_linear_share.py"

# ----------------------------------------------------------------------------------------------------------
# Part B: architecture checks before any training (seconds each)
# ----------------------------------------------------------------------------------------------------------
for name in exp01d_certificate_ablation_confirm exp03_chain_mamba exp03b_fair_readout exp03c_gru_anchor \
            exp03d_mlp_anchor exp04_memory_removed exp05_memory_removed_ablations; do
    run_step "architecture check $name" \
        python "$ROOT/tools/check_model.py" \
            --config "$ROOT/configs/experiments/$name.yaml"
done

# ----------------------------------------------------------------------------------------------------------
# Part C: training, seed 0, processor
#   Fast experiments first, so the main results exist early even if the slow ones take long.
# ----------------------------------------------------------------------------------------------------------

# Our predictor, Chain-Mamba with memory, and the width sweep (7 arms)
train_experiment exp04_memory_removed

# Ablations of our predictor (7 arms, new)
train_experiment exp05_memory_removed_ablations

# Fair memory-free and recurrent rivals with the anchor and the new training
train_experiment exp03d_mlp_anchor
train_experiment exp03c_gru_anchor

# Long Short-Term Memory network with and without the anchor, original Mamba with the anchor (slow, about 30 min).
# chain_mamba_recipe is left out here: the same model is already trained in exp04.
train_experiment exp03b_fair_readout lstm_anchor_recipe lstm_recipe full_mamba_anchor_recipe

# Chain-Mamba with old training, without its memory margin, and the original Mamba with the new training
train_experiment exp03_chain_mamba

# Stability guarantee on / removed for the original Mamba, three training methods (9 arms, the slowest part)
train_experiment exp01d_certificate_ablation_confirm

# ----------------------------------------------------------------------------------------------------------
# Part D: diagnosis of the trained models (no training)
#   Skipped in quick mode: these tools read the real (not "_quick") run folders.
# ----------------------------------------------------------------------------------------------------------
if [ "$QUICK" = "yes" ]; then
    echo ""
    echo "Part D (diagnosis) skipped in quick mode."
else
    run_step "diagnosis: timing or shape, feedback or pile-up" \
        python "$ROOT/tools/diagnose_errors.py" \
            --config "$ROOT/configs/analysis/arxiv_diagnosis.yaml" \
            --device "$DEVICE"
    run_step "diagnosis: do one-step mistakes cancel?" \
        python "$ROOT/tools/diagnose_followup.py" \
            --config "$ROOT/configs/analysis/arxiv_followup.yaml" \
            --device "$DEVICE"
fi

# ----------------------------------------------------------------------------------------------------------
# Part E: closed-loop control (bring the oscillator to rest from 100 starts)
# ----------------------------------------------------------------------------------------------------------
OUR_CHECKPOINT="$ROOT/outputs/exp04_memory_removed$SUFFIX/runs/chain_mamba_no_memory_seed$SEED/checkpoint.pt"

for control_config in mpc01_stabilise mpc01b_faster_solver mpc01c_offset_free; do
    run_step "closed-loop control with our predictor: $control_config" \
        python "$ROOT/tools/run_mpc.py" \
            --config "$ROOT/configs/control/$control_config.yaml" \
            --checkpoint "$OUR_CHECKPOINT" \
            --device "$DEVICE" \
            --quick "$QUICK_OPTION"
done

# The rivals, all with exactly the step-1c settings (same starts, solver and offset-free correction)
control_rival chain_mamba_with_memory exp04_memory_removed chain_mamba_recipe
control_rival gru exp03c_gru_anchor gru_anchor_recipe
control_rival lstm exp03b_fair_readout lstm_anchor_recipe
control_rival mlp exp03d_mlp_anchor mlp_anchor_recipe
control_rival full_mamba exp03b_fair_readout full_mamba_anchor_recipe

# ----------------------------------------------------------------------------------------------------------
# Part F: one summary with every table
# ----------------------------------------------------------------------------------------------------------
run_step "collect every result into one summary" \
    python "$ROOT/tools/arxiv_tables.py" \
        --quick "$QUICK_OPTION"

# ----------------------------------------------------------------------------------------------------------
# The end: what worked, what did not, how long it took
# ----------------------------------------------------------------------------------------------------------
END_SECONDS=$(date +%s)
TOTAL_MINUTES=$(( (END_SECONDS - START_SECONDS) / 60 ))

echo ""
echo "=================================================================================="
echo "Finished in about $TOTAL_MINUTES minutes. ${#PASSED_STEPS[@]} steps worked, ${#FAILED_STEPS[@]} failed."
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    echo "Failed steps (run this script again after fixing; finished training runs are skipped):"
    for step in "${FAILED_STEPS[@]}"; do
        echo "  - $step"
    done
fi
echo "All tables: $ROOT/outputs/arxiv_seed0$SUFFIX/summary.md"
echo "Step logs:  $LOG_FOLDER/"
echo "=================================================================================="

# Exit code 1 if anything failed, so a failed run is easy to spot
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    exit 1
fi
exit 0
