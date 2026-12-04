#!/usr/bin/env bash
# ==========================================================================================================
# EVERY experiment of the paper, in one file (experiments branch, seed 0, processor only).
#
#   bash run_all_experiments.sh                 # everything, in the order below
#   bash run_all_experiments.sh tether          # Part 1 only: the Tether library on both systems
#   bash run_all_experiments.sh four_tank       # Part 2 only: the fair four-tank baselines (research code)
#   bash run_all_experiments.sh vanderpol       # Part 3 only: every Van der Pol research experiment
#
# Code check first (tiny runs, the numbers mean nothing):
#
#   QUICK=yes bash run_all_experiments.sh
#
# What runs, in order (rough times on the home Ubuntu processor):
#
#   Part 1  Tether library (tether/ + equations/, the same code as the main branch)        about 1 hour
#             Van der Pol:  train -> prediction test -> 3 brand-new test trajectories
#                           -> brand-new test trajectory with a chirp input -> model predictive control
#             Four-tank:    train -> prediction test -> 3 brand-new test trajectories
#                           -> model predictive control (about 25 minutes)
#
#   Part 2  Four-tank fair baselines, research code (train.py, exp06)                      about 1 hour
#             Tether (memory removed), Long Short-Term Memory network, gated recurrent unit,
#             plain feed-forward network, Chain-Mamba with memory, full Mamba (all with the anchor
#             and the new recipe), and full Mamba with the earlier training
#
#   Part 3  Van der Pol research experiments (the arXiv set)                                about 4-6 hours
#             A math checks, B architecture checks, C training (exp04, exp05, exp03d, exp03c, exp03b,
#             exp03, exp01d), D diagnosis, E model predictive control with every rival, F one summary
#
# If one step fails, the script writes it down, carries on, and lists every failed step at the end.
# Everything printed is also saved in outputs/run_all_logs/ (one log file per step).
# Research-code training resumes by default: run the same command again and finished runs are skipped.
# ==========================================================================================================

# Do NOT stop at the first failure (each step's success or failure is recorded instead)
set -u

# ----------------------------------------------------------------------------------------------------------
# Step 0: settings
# ----------------------------------------------------------------------------------------------------------

# The repository folder = the folder of this script. Every command uses full paths from here.
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Which part to run: all (default), tether, four_tank or vanderpol
PART="${1:-all}"

SEED=0
DEVICE=cpu                     # processor only, so every number comes from the same kind of machine

# Seeds of the brand-new test trajectories for the Tether prediction test
NEW_TEST_SEEDS=(777 778 779)

# QUICK=yes -> code check only. Output folders then end in "_quick" and nothing is mixed with the real runs.
QUICK="${QUICK:-no}"
if [ "$QUICK" = "yes" ]; then
    QUICK_OPTION="yes"
    SUFFIX="_quick"
else
    QUICK_OPTION="no"
    SUFFIX=""
fi

LOG_FOLDER="$ROOT/outputs/run_all_logs$SUFFIX"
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
#   trains seed 0 of one research-code experiment on the processor (all arms, or only the arms given)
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
#   Van der Pol closed-loop control with the step-1c settings, planning with a rival's trained model
control_rival() {
    local short_name="$1"
    local experiment="$2"
    local arm="$3"
    local checkpoint="$ROOT/outputs/$experiment$SUFFIX/runs/${arm}_seed$SEED/checkpoint.pt"

    run_step "Van der Pol closed-loop control with $short_name (step-1c settings)" \
        python "$ROOT/tools/run_mpc.py" \
            --config "$ROOT/configs/control/mpc01c_offset_free.yaml" \
            --checkpoint "$checkpoint" \
            --device "$DEVICE" \
            --quick "$QUICK_OPTION" \
            --output-root "$ROOT/outputs/arxiv_control_rivals$SUFFIX/$short_name"
}

# tether <system> <task> [extra options ...]
#   one run of the Tether library (run.py), on the processor
tether() {
    local system="$1"
    local task="$2"
    shift 2

    run_step "Tether library: $system, $task $*" \
        python "$ROOT/run.py" \
            --system "$system" \
            --task "$task" \
            --device "$DEVICE" \
            --quick "$QUICK_OPTION" \
            "$@"
}

echo "Every experiment — part: $PART, seed $SEED, device $DEVICE, quick mode: $QUICK"
echo "Repository: $ROOT"
if [ "$QUICK" = "yes" ]; then
    echo "QUICK MODE: code check only. Do not interpret any number from this run."
fi

# ==========================================================================================================
# Part 1: the Tether library on both systems
#   Results: results/<system>/training|predict|control/<date_time>/  (summary.md + plots/ in each)
#   predict and control always use the NEWEST trained model of that system, so train comes first.
# ==========================================================================================================
if [ "$PART" = "all" ] || [ "$PART" = "tether" ]; then

    # ---------------- Van der Pol oscillator ----------------
    # 1. train, then the prediction test on the usual test trajectory (expected: 0.04761 at 50 steps)
    tether van_der_pol train

    # 2. brand-new test trajectories (new random starts and inputs, made at test time)
    for test_seed in "${NEW_TEST_SEEDS[@]}"; do
        tether van_der_pol predict \
            --new-test-data yes \
            --test-seed "$test_seed"
    done

    # 3. a brand-new test trajectory driven by a signal never seen in training (chirp instead of multisine)
    tether van_der_pol predict \
        --new-test-data yes \
        --test-seed 777 \
        --input-signal chirp

    # 4. model predictive control (expected: 100 of 100 at rest, about +3% against the true equations)
    tether van_der_pol control

    # ---------------- Four-tank process ----------------
    # 1. train, then the prediction test (expected: about 0.00229 at 50 steps)
    tether four_tank train

    # 2. brand-new test trajectories
    for test_seed in "${NEW_TEST_SEEDS[@]}"; do
        tether four_tank predict \
            --new-test-data yes \
            --test-seed "$test_seed"
    done

    # 3. model predictive control (expected: 100 of 100 at rest, +0% against the true equations, about 25 min)
    tether four_tank control
fi

# ==========================================================================================================
# Part 2: fair baselines on the four-tank process (research code)
#   Results: outputs/exp06_four_tank_fair_baselines/summary.md
# ==========================================================================================================
if [ "$PART" = "all" ] || [ "$PART" = "four_tank" ]; then

    run_step "architecture check exp06_four_tank_fair_baselines" \
        python "$ROOT/tools/check_model.py" \
            --config "$ROOT/configs/experiments/exp06_four_tank_fair_baselines.yaml"

    # fast arms first, the slow full Mamba arms last
    train_experiment exp06_four_tank_fair_baselines \
        chain_mamba_no_memory \
        lstm_anchor_recipe \
        gru_anchor_recipe \
        mlp_anchor_recipe \
        chain_mamba_recipe

    train_experiment exp06_four_tank_fair_baselines \
        full_mamba_anchor_recipe \
        full_mamba_old
fi

# ==========================================================================================================
# Part 3: every Van der Pol research experiment (the arXiv set)
#   Results: outputs/<experiment>/summary.md, and every table in outputs/arxiv_seed0/summary.md
# ==========================================================================================================
if [ "$PART" = "all" ] || [ "$PART" = "vanderpol" ]; then

    # ---------------- A: mathematical checks (no training, seconds each) ----------------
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

    # ---------------- B: architecture checks before any training (seconds each) ----------------
    for name in exp01d_certificate_ablation_confirm exp03_chain_mamba exp03b_fair_readout exp03c_gru_anchor \
                exp03d_mlp_anchor exp04_memory_removed exp05_memory_removed_ablations; do
        run_step "architecture check $name" \
            python "$ROOT/tools/check_model.py" \
                --config "$ROOT/configs/experiments/$name.yaml"
    done

    # ---------------- C: training, seed 0, processor (fast experiments first) ----------------
    # memory removed (Tether), Chain-Mamba with memory, and the width sweep (7 arms)
    train_experiment exp04_memory_removed

    # ablations of the memory-removed predictor (7 arms)
    train_experiment exp05_memory_removed_ablations

    # fair rivals with the anchor and the new recipe
    train_experiment exp03d_mlp_anchor
    train_experiment exp03c_gru_anchor

    # Long Short-Term Memory network with and without the anchor, full Mamba with the anchor (slow, ~30 min)
    train_experiment exp03b_fair_readout \
        lstm_anchor_recipe \
        lstm_recipe \
        full_mamba_anchor_recipe

    # Chain-Mamba with the earlier training, without its memory margin, and full Mamba with the new training
    train_experiment exp03_chain_mamba

    # stability guarantee on / removed for the original Mamba, three training methods (9 arms, the slowest)
    train_experiment exp01d_certificate_ablation_confirm

    # ---------------- D: diagnosis of the trained models (skipped in quick mode) ----------------
    if [ "$QUICK" = "yes" ]; then
        echo ""
        echo "Part 3D (diagnosis) skipped in quick mode."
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

    # ---------------- E: closed-loop control (bring the oscillator to rest from 100 starts) ----------------
    OUR_CHECKPOINT="$ROOT/outputs/exp04_memory_removed$SUFFIX/runs/chain_mamba_no_memory_seed$SEED/checkpoint.pt"

    for control_config in mpc01_stabilise mpc01b_faster_solver mpc01c_offset_free; do
        run_step "Van der Pol closed-loop control with our predictor: $control_config" \
            python "$ROOT/tools/run_mpc.py" \
                --config "$ROOT/configs/control/$control_config.yaml" \
                --checkpoint "$OUR_CHECKPOINT" \
                --device "$DEVICE" \
                --quick "$QUICK_OPTION"
    done

    # every rival with exactly the step-1c settings (same starts, solver and offset-free correction)
    control_rival chain_mamba_with_memory exp04_memory_removed chain_mamba_recipe
    control_rival gru exp03c_gru_anchor gru_anchor_recipe
    control_rival lstm exp03b_fair_readout lstm_anchor_recipe
    control_rival mlp exp03d_mlp_anchor mlp_anchor_recipe
    control_rival full_mamba exp03b_fair_readout full_mamba_anchor_recipe

    # ---------------- F: one summary with every Van der Pol table ----------------
    run_step "collect every Van der Pol result into one summary" \
        python "$ROOT/tools/arxiv_tables.py" \
            --quick "$QUICK_OPTION"
fi

# ==========================================================================================================
# The end: what worked, what did not, how long it took
# ==========================================================================================================
END_SECONDS=$(date +%s)
TOTAL_MINUTES=$(( (END_SECONDS - START_SECONDS) / 60 ))

echo ""
echo "=================================================================================="
echo "Finished in about $TOTAL_MINUTES minutes. ${#PASSED_STEPS[@]} steps worked, ${#FAILED_STEPS[@]} failed."
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    echo "Failed steps (run this script again after fixing; finished research-code runs are skipped):"
    for step in "${FAILED_STEPS[@]}"; do
        echo "  - $step"
    done
fi
echo "Where the results are:"
echo "  Tether library:          results/van_der_pol/  and  results/four_tank/"
echo "  Four-tank baselines:     outputs/exp06_four_tank_fair_baselines$SUFFIX/summary.md"
echo "  Van der Pol experiments: outputs/arxiv_seed0$SUFFIX/summary.md"
echo "  Step logs:               $LOG_FOLDER/"
echo "=================================================================================="

# Exit code 1 if anything failed, so a failed run is easy to spot
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    exit 1
fi
exit 0
