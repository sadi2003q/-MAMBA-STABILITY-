# Cascaded tanks (simulated): the 6 runs

Prediction only (no control.yaml): in the plan this system tests prediction, not control.
Run 0 first. Then Run 1 (train), because every predict run uses the NEWEST trained cascaded-tanks model.

## Run 0: Quick code check (never read its numbers)

A very small run (a minute or two) that only checks the new cascaded-tanks files load and nothing crashes.

```bash
python run.py \
    --system cascaded_tanks \
    --task train \
    --device cpu \
    --quick yes
```

## Run 1: Train

Trains Tether on the simulated cascaded-tanks data with chains that grow from 5 to 50 samples.
Then tests the trained model at 10, 20, 50 and 100 samples ahead (40 to 400 seconds).

```bash
python run.py \
    --system cascaded_tanks \
    --task train \
    --device cpu \
    --quick no
```

## Run 2: Predict on new test data (seed 777)

Loads the newest trained model (no training) and tests it on a brand-new trajectory.
Seed 777 decides the random starting levels and the random pump signal of that trajectory.

```bash
python run.py \
    --system cascaded_tanks \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777
```

## Run 3: Predict on new test data (seed 778)

Same test as Run 2, on a second brand-new trajectory (seed 778).

```bash
python run.py \
    --system cascaded_tanks \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 778
```

## Run 4: Predict on new test data (seed 779)

Same test as Run 2, on a third brand-new trajectory (seed 779).
Three seeds together show how much the error changes from one trajectory to another.

```bash
python run.py \
    --system cascaded_tanks \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779
```

## Run 5: Predict with a new kind of input (step and hold)

Tests the model on a brand-new trajectory where the pump voltage is held, then jumps (step and hold).
Training used only smooth multisine pump signals, so the sudden jumps (and the overflows they cause)
check a kind of input Tether has never seen.

```bash
python run.py \
    --system cascaded_tanks \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777 \
    --input-signal step_and_hold
```
