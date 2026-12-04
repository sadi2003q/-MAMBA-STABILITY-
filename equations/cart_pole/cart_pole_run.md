# Cart-pole: the 10 runs

Run 0 first. Then Run 1 (train), because every predict and control run uses the NEWEST trained cart-pole model.

## Run 0: Quick code check (never read its numbers)

A very small run (a minute or two) that only checks the new cart-pole files load and nothing crashes.

```bash
python run.py \
    --system cart_pole \
    --task train \
    --device cpu \
    --quick yes
```

## Run 1: Train

Trains Tether on the cart-pole data with chains that grow from 5 to 50 steps.
Then tests the trained model at 10, 20, 50 and 100 steps ahead.

```bash
python run.py \
    --system cart_pole \
    --task train \
    --device cpu \
    --quick no
```

## Run 2: Predict on new test data (seed 777)

Loads the newest trained model (no training) and tests it on a brand-new trajectory.
Seed 777 decides the random start and the random pushes of that trajectory.

```bash
python run.py \
    --system cart_pole \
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
    --system cart_pole \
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
    --system cart_pole \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779
```

## Run 5: Predict with a new kind of input (chirp)

Tests the model on a brand-new trajectory driven by a chirp push (a wave whose speed keeps rising).
Training used only multisine pushes, so this checks a kind of input Tether has never seen.

```bash
python run.py \
    --system cart_pole \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777 \
    --input-signal chirp
```

## Run 6: Model predictive control (balance the pole upright)

Uses the trained Tether model to keep the pole upright and bring the cart back to the centre,
from 100 starting points near upright (seed 2026 in control.yaml).
Compares it with no control (the pole falls) and with the same controller using the true equation.

```bash
python run.py \
    --system cart_pole \
    --task control \
    --device cpu \
    --quick no
```

## Run 7: Model predictive control from new starting points (seed 777)

Same control test as Run 6, from 100 brand-new starting points chosen by seed 777.

```bash
python run.py \
    --system cart_pole \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 777
```

## Run 8: Model predictive control from new starting points (seed 778)

Same control test as Run 6, from a second set of brand-new starting points (seed 778).

```bash
python run.py \
    --system cart_pole \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 778
```

## Run 9: Model predictive control from new starting points (seed 779)

Same control test as Run 6, from a third set of brand-new starting points (seed 779).
Together, Runs 6 to 9 show how much the control result changes from one set of starting points to another.

```bash
python run.py \
    --system cart_pole \
    --task control \
    --device cpu \
    --quick no \
    --start-seed 779
```
