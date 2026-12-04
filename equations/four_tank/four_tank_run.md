# Four-tank process: the 5 runs

## Run 1: Train

Trains Tether on the four-tank data with chains that grow from 5 to 50 steps.
Then tests the trained model at 10, 20, 50 and 100 steps ahead.

```bash
python ~/Coding/mamba-stability/run.py \
    --system four_tank \
    --task train \
    --device cpu \
    --quick no
```

## Run 2: Predict on new test data (seed 777)

Loads the newest trained model (no training) and tests it on a brand-new trajectory.
Seed 777 decides the random starting water levels and the random pump inputs of that trajectory.

```bash
python ~/Coding/mamba-stability/run.py \
    --system four_tank \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777
```

## Run 3: Predict on new test data (seed 778)

Same test as Run 2, on a second brand-new trajectory (seed 778).
Shows whether the result holds on different data.

```bash
python ~/Coding/mamba-stability/run.py \
    --system four_tank \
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
python ~/Coding/mamba-stability/run.py \
    --system four_tank \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779
```

## Run 5: Model predictive control

Uses the trained Tether model to bring all four water levels to their goal from 100 starting points.
Compares it with no control and with the same controller using the true equation (the slowest run, about 25 minutes).

```bash
python ~/Coding/mamba-stability/run.py \
    --system four_tank \
    --task control \
    --device cpu \
    --quick no
```
