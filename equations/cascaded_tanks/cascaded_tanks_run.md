# Cascaded tanks (simulated): the 10 runs

Run 0 first. Then Run 1 (train), because every predict and control run uses the NEWEST trained
cascaded-tanks model. Runs 6 to 9 (control) were added on 4 Dec 2026; the plan had prediction only.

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
```

## Run 2: Predict on new test data (seed 777)

Loads the newest trained model (no training) and tests it on a brand-new trajectory.
Seed 777 decides the random starting levels and the random pump signal of that trajectory.

```bash
python run.py \
    --system cascaded_tanks \
    --task predict \
    --device cpu \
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
    --new-test-data yes \
    --test-seed 777 \
    --input-signal step_and_hold
```

## Run 6: Model predictive control (hold the lower tank at 7.438 V)

Uses the trained Tether model to bring the lower tank to its goal level with the pump, from 100 starting
levels (seed 2026 in control.yaml). Compares it with no control and with the same controller using the true
equation. Check the true-equation line first: if it does not bring all 100 starts to rest, the solver settings
need fixing before Tether's result means anything.

```bash
python run.py \
    --system cascaded_tanks \
    --task control \
    --device cpu
```

## Run 7: Model predictive control from new starting points (seed 777)

```bash
python run.py \
    --system cascaded_tanks \
    --task control \
    --device cpu \
    --start-seed 777
```

## Run 8: Model predictive control from new starting points (seed 778)

```bash
python run.py \
    --system cascaded_tanks \
    --task control \
    --device cpu \
    --start-seed 778
```

## Run 9: Model predictive control from new starting points (seed 779)

Together, Runs 6 to 9 show how much the control result changes from one set of starting points to another.

```bash
python run.py \
    --system cascaded_tanks \
    --task control \
    --device cpu \
    --start-seed 779
```
