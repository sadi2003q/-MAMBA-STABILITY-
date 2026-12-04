#!/usr/bin/env bash
# ==========================================================================================================
# EVERY Tether experiment, in one file (experiments branch, seed 0, processor only).
#
#   bash run_all_experiments.sh                  # both systems, in the order below
#   bash run_all_experiments.sh van_der_pol      # the Van der Pol oscillator only
#   bash run_all_experiments.sh four_tank        # the four-tank process only
#
# Code check first (tiny runs, the numbers mean nothing):
#
#   QUICK=yes bash run_all_experiments.sh
#
# What runs, for each system (rough times on the home Ubuntu processor):
#
#   1. train         train Tether, then test it at 10, 20, 50 and 100 steps          (about 3 min)
#   2. predict       test the trained model on 3 brand-new test trajectories           (about 1 min each)
#   3. predict       Van der Pol only: a brand-new trajectory driven by a chirp signal (never seen in training)
#   4. control       model predictive control from 100 starting points                 (Van der Pol about
#                                                                                       5 min, four-tank about 25 min)
#
# Expected results (earlier runs, seed 0, processor):
#   Van der Pol:  50-step chained error 0.04761; control 100 of 100 at rest, about +3% against the true equation
#   Four-tank:    50-step chained error 0.00229; control 100 of 100 at rest, +0% against the true equation
#
# Results:   results/<system>/training|predict|control/<date and time>/   (summary.md and plots/ in each)
# Step logs: results/run_all_logs/  (one log file per step)
# If one step fails, the script writes it down, carries on, and lists every failed step at the end.
# ==========================================================================================================

# Do NOT stop at the first failure (each step's success or failure is recorded instead)
set -u

# ----------------------------------------------------------------------------------------------------------
# Step 0: settings
# ----------------------------------------------------------------------------------------------------------

# The repository folder = the folder of this script. Every command uses full paths from here.
ROOT="$(cd "$(dirname "$0")" && pwd)"

# Which system to run: all (default), van_der_pol or four_tank
PART="${1:-all}"

DEVICE=cpu                     # processor only, so every number comes from the same kind of machine

# Seeds of the brand-new test trajectories
NEW_TEST_SEEDS=(777 778 779)

# QUICK=yes -> code check only (the library marks those runs "_quick" and never mixes them with real ones)
QUICK="${QUICK:-no}"
if [ "$QUICK" = "yes" ]; then
    QUICK_OPTION="yes"
    SUFFIX="_quick"
else
    QUICK_OPTION="no"
    SUFFIX=""
fi

LOG_FOLDER="$ROOT/results/run_all_logs$SUFFIX"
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

# ----------------------------------------------------------------------------------------------------------
# tether <system> <task> [extra options ...]
#   one run of the Tether library (run.py), on the processor
# ----------------------------------------------------------------------------------------------------------
tether() {
    local system="$1"
    local task="$2"
    shift 2

    run_step "$system: $task $*" \
        python "$ROOT/run.py" \
            --system "$system" \
            --task "$task" \
            --device "$DEVICE" \
            --quick "$QUICK_OPTION" \
            "$@"
}

echo "Every Tether experiment — systems: $PART, device $DEVICE, quick mode: $QUICK"
echo "Repository: $ROOT"
if [ "$QUICK" = "yes" ]; then
    echo "QUICK MODE: code check only. Do not interpret any number from this run."
fi

# ==========================================================================================================
# Van der Pol oscillator
#   predict and control always use the NEWEST trained model of the system, so train comes first.
# ==========================================================================================================
if [ "$PART" = "all" ] || [ "$PART" = "van_der_pol" ]; then

    # 1. train, then the prediction test on the usual test trajectory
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

    # 4. model predictive control
    tether van_der_pol control
fi

# ==========================================================================================================
# Four-tank process
# ==========================================================================================================
if [ "$PART" = "all" ] || [ "$PART" = "four_tank" ]; then

    # 1. train, then the prediction test on the usual test trajectory
    tether four_tank train

    # 2. brand-new test trajectories
    for test_seed in "${NEW_TEST_SEEDS[@]}"; do
        tether four_tank predict \
            --new-test-data yes \
            --test-seed "$test_seed"
    done

    # 3. model predictive control (the slowest step: the true-equation controller needs about 20 minutes)
    tether four_tank control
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
    echo "Failed steps:"
    for step in "${FAILED_STEPS[@]}"; do
        echo "  - $step"
    done
fi
echo "Results:   results/van_der_pol/  and  results/four_tank/   (summary.md and plots/ in every run folder)"
echo "Step logs: $LOG_FOLDER/"
echo "=================================================================================="

# Exit code 1 if anything failed, so a failed run is easy to spot
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    exit 1
fi
exit 0
