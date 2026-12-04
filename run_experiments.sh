#!/usr/bin/env bash
# ==========================================================================================================
# Every Tether experiment: 14 runs (Van der Pol 9, four-tank 5).
#
# Best way: copy ONE run at a time into the terminal (the same commands are in
#   equations/van_der_pol/vdp_run.md  and  equations/four_tank/four_tank_run.md).
#
# Or run everything in order (about an hour on the processor):
#   bash run_experiments.sh
#
# Order matters for each system: Run 1 (train) first, because predict and control
# use the NEWEST trained model of that system.
# ==========================================================================================================

# The repository folder = the folder of this file (so it works at home and on Kaggle)
ROOT="$(cd "$(dirname "$0")" && pwd)"


# ==========================================================================================================
# Van der Pol oscillator (9 runs)
# ==========================================================================================================

# Run 1: train (also tests at 10, 20, 50 and 100 steps)
python "$ROOT/run.py" \
    --system van_der_pol \
    --task train \
    --device cpu \
    --quick no

# Run 2: predict on new test data, seed 777
python "$ROOT/run.py" \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777

# Run 3: predict on new test data, seed 778
python "$ROOT/run.py" \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 778

# Run 4: predict on new test data, seed 779
python "$ROOT/run.py" \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779

# Run 5: predict with an input signal never seen in training (chirp)
python "$ROOT/run.py" \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777 \
    --input-signal chirp

# Run 6: model predictive control (starting points: seed 2026 in control.yaml)
python "$ROOT/run.py" \
    --system van_der_pol \
    --task control \
    --device cpu \
    --quick no

# Run 7: model predictive control from new starting points, seed 777
python "$ROOT/run.py" \
    --system van_der_pol \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 777

# Run 8: model predictive control from new starting points, seed 778
python "$ROOT/run.py" \
    --system van_der_pol \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 778

# Run 9: model predictive control from new starting points, seed 779
python "$ROOT/run.py" \
    --system van_der_pol \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 779


# ==========================================================================================================
# Four-tank process (5 runs)
# ==========================================================================================================

# Run 1: train (also tests at 10, 20, 50 and 100 steps)
python "$ROOT/run.py" \
    --system four_tank \
    --task train \
    --device cpu \
    --quick no

# Run 2: predict on new test data, seed 777
python "$ROOT/run.py" \
    --system four_tank \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777

# Run 3: predict on new test data, seed 778
python "$ROOT/run.py" \
    --system four_tank \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 778

# Run 4: predict on new test data, seed 779
python "$ROOT/run.py" \
    --system four_tank \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779

# Run 5: model predictive control (the slowest run, about 25 minutes)
python "$ROOT/run.py" \
    --system four_tank \
    --task control \
    --device cpu \
    --quick no
