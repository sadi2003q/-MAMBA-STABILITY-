# Tether — chained prediction for controlled dynamical systems

**Tether** is a small learned predictor for controlled dynamical systems. It predicts many steps ahead by
feeding its own predictions back in ("chained prediction"), and it is trained with
**Progressive Horizon Training**: short chains first, then longer ones.

You write **two files** for your system: the equation and the knobs. The library does the rest:

1. makes all training data from your equation,
2. trains Tether,
3. tests chained prediction at several horizons (for example 10, 20, 50 and 100 steps),
4. draws the true system next to Tether's prediction,
5. optionally runs **model predictive control** with Tether, with offset-free correction, and compares it
   with control that uses the true equation.

---

## Quick start

### On Kaggle

```
git clone https://github.com/sadi2003q/-MAMBA-STABILITY-.git /kaggle/working/-MAMBA-STABILITY-
```

```
python /kaggle/working/-MAMBA-STABILITY-/run.py \
    --system van_der_pol \
    --task train
```

```
python /kaggle/working/-MAMBA-STABILITY-/run.py \
    --system van_der_pol \
    --task control
```

Every library needed is already installed on Kaggle.

### On your own machine

```
conda env create -f environment.yml
conda activate tether
python run.py --system van_der_pol --task train
python run.py --system van_der_pol --task predict
python run.py --system van_der_pol --task control
```

| Task | What it does |
|---|---|
| `--task train` | trains a NEW model, then runs the prediction test (old models are kept) |
| `--task predict` | loads a trained model (newest, or `--model PATH`) and runs only the prediction test, no training |
| `--task control` | model predictive control with a trained model (newest, or `--model PATH`) |

### Code check first (one or two minutes)

Add `--quick yes` to either command. It runs a very small version only to check that everything works;
never read its numbers.

---

## Folder layout

```
├── run.py                        STARTING FILE (train or control)
├── environment.yml               libraries (conda)
│
├── tether/                       THE LIBRARY
│   ├── load_equation.py          reads equation.py + config.yaml + control.yaml and checks them
│   ├── make_data.py              simulates the training data from the equation
│   ├── input_signals.py          the six input-signal types used to make the data
│   ├── model.py                  the Tether predictor
│   ├── training.py               Progressive Horizon Training
│   ├── predict.py                chained prediction for any number of steps, horizon test
│   ├── report.py                 numbers, summary, training log
│   ├── visualize.py              pictures: true system vs Tether
│   ├── pipeline.py               the whole tasks: train_system(), predict_system()
│   ├── maths.py                  sin, cos, exp, sqrt ... for your equation file
│   ├── console.py                screen messages and the log file
│   └── control/                  MODEL PREDICTIVE CONTROL
│       ├── predictors.py         true-equation predictor and Tether predictor
│       ├── controller.py         the planner (cost, solver, offset-free correction)
│       ├── closed_loop.py        runs a controller on the real system, step by step
│       ├── control_report.py     medians, pass rules, summary
│       ├── control_visualize.py  pictures
│       └── control_pipeline.py   the whole control task: control_system()
│
├── equations/                    ONE FOLDER PER SYSTEM
│   ├── van_der_pol/
│   │   ├── equation.py           the physics
│   │   ├── config.yaml           knobs: data, simulation, model, training, horizons
│   │   └── control.yaml          knobs: model predictive control
│   └── four_tank/                the same three files for the four-tank process
│
└── results/                      ONE FOLDER PER SYSTEM, ONE FOLDER PER RUN
    └── van_der_pol/
        ├── training/<date_time>/ model.pt, metrics.json, summary.md, train_log.csv, log.txt,
        │                         config_used.yaml, plots/
        ├── predict/<date_time>/  metrics.json, summary.md, log.txt, config_used.yaml, plots/
        └── control/<date_time>/  results.csv, metrics.json, summary.md, log.txt, control_used.yaml, plots/
```

---

## Adding a new system

1. Copy `equations/van_der_pol/` to `equations/<your_system>/`.
2. In `equation.py`: change `state_names`, `input_names`, the fixed numbers and the `equation` function.
   Use only `+ - * / **`; for `sin`, `cos`, `exp`, `sqrt`, `tanh` use `from tether import maths`.
3. In `config.yaml`: change `time_step`, `start_range`, `input_centre`, `input_amplitude`
   (one entry per state or input name).
4. In `control.yaml` (only for control): change the goal, the weights and the input limits.
5. Run `python run.py --system <your_system> --task train --quick yes` to check, then without `--quick`.

If a file is wrong, the library stops **before** any slow work and says what to fix.

---

## Input signals (how the training data is made)

The library makes the training data by driving your equation with a made-up input signal. Choose it in
`config.yaml` (`data.input_signal.type`), or for one run with `--input-signal TYPE`:

| `type` | What it looks like | Good for |
|---|---|---|
| `multisine` | many sine waves added together | fast, smooth systems |
| `step_and_hold` | a random level, held for a while, then a jump | slow or switched systems |
| `binary_switching` | jumps between only the lowest and the highest value | a quick wide-range test signal |
| `chirp` | one sine wave that gets steadily faster, sweep after sweep | slow-to-fast behaviour |
| `random_each_step` | a new random value at every step | rough, noise-like excitation |
| `custom` | your own function in `equation.py` | anything else |

Every built-in type stays between `input_centre - input_amplitude` and `input_centre + input_amplitude`, and has
its own optional knobs (see the `input_signal` block of any example `config.yaml`). A custom signal is one
function in your `equation.py`:

```python
def make_input_signal(number_of_steps, time_step, rng):
    # use rng for every random draw, so the data is fixed by data_seed
    # return an array of shape [number_of_steps, number_of_inputs]
    ...
```

`--input-signal` with `--task predict --new-test-data yes` changes the signal of the brand-new test
trajectory only. For example: train on multisine, then test on chirp, a signal the model has never seen.

## Simulation methods (how the true system is stepped forward in time)

`equation.py` gives the rate of change of every state; the library steps it forward in small steps.
Choose the method in `config.yaml`, or for one run with `--simulation-method METHOD`:

```yaml
simulation:
  method: runge_kutta_4     # euler | midpoint | heun | runge_kutta_3 | runge_kutta_4
  substeps: 10              # small steps inside one time step
  lower_limits:             # optional, for example a level never below 0
    some_state: 0.0
```

| `method` | Slopes per small step | Accuracy (order) | In short |
|---|---|---|---|
| `euler` | 1 | 1 | walk straight along the slope at the start |
| `midpoint` | 2 | 2 | use the slope found half-way through the step |
| `heun` | 2 | 2 | average the slopes at the start and at the end |
| `runge_kutta_3` | 3 | 3 | Kutta's third-order method |
| `runge_kutta_4` | 4 | 4 | the classic fourth-order Runge-Kutta method |

Without a `simulation` block: `euler`, 1 substep. What `--simulation-method` changes:

- `--task train`: all the data of that run; the method is saved with the model.
- `--task predict`: the test trajectory only (the same start and inputs, simulated again); the training data
  and normalisation stay as the model was trained, so this tests a model on data from a different simulator.
- `--task control`: the "real" system and the true-equation controller.

Without the option, predict and control use the method the model was trained with.

## The horizon knobs (config.yaml)

| Knob | Meaning |
|---|---|
| `training.horizon_start` | chain length in the first epoch (5) |
| `training.horizon_final` | longest chain used in training (50) |
| `training.horizon_growth_epochs` | epochs to grow from start to final (25) |
| `prediction.horizons_to_test` | horizons reported in the results ([10, 20, 50, 100]) |

Testing at a horizon longer than `horizon_final` shows whether one trained model works further ahead than
it was trained for. To test new horizons without training again, change `horizons_to_test` and run
`--task predict`.

## Testing on brand-new data

The usual test trajectory is never used in training, but it is the same one in every run (it comes from
`data_seed`). For a completely fresh check, set in `config.yaml`:

```yaml
prediction:
  new_test_data:
    use: true
    seed: 777          # try several seeds: 777, 778, 779 ...
```

and run `--task predict`. Tether is then tested on a new trajectory (new random starts, new control signal),
made at test time. Widen `start_range` or `input_amplitude` in the same block to test **outside** the ranges
Tether was trained on. The summary always says which test data was used.

The same can be switched on for one run from the command line, without editing the file:

```
python run.py --system van_der_pol --task predict --new-test-data yes --test-seed 778
```

For control, the starting points are random too, chosen by `start_seed` in `control.yaml` (2026), so every
control run gives the same numbers. Give a new seed to test the controllers from brand-new starting points
(the same new points for all three controllers):

```
python run.py --system van_der_pol --task control --start-seed 777
```

---

## Systems included

| System | Folder | Simulation | Input signal |
|---|---|---|---|
| Van der Pol oscillator | `van_der_pol` | forward Euler, time step 0.1 s | multisine, push ±15 |
| Four-tank process | `four_tank` | Runge-Kutta 4, 10 substeps, time step 5 s, levels ≥ 0 | step and hold, pumps 0–4 |
| Cart-pole | `cart_pole` | Runge-Kutta 4, 10 substeps, time step 0.1 s | multisine, push ±20 |
| Cascaded tanks (simulated, prediction only) | `cascaded_tanks` | Runge-Kutta 4, 20 substeps, time step 4 s, levels ≥ 0 | multisine, pump 1–10 V |

Van der Pol and four-tank follow Cevaal, de Jong and Lazar (2026); the settings they do not report are marked in
each `config.yaml`. Cart-pole and cascaded tanks use our own settings, also explained in their `config.yaml`.

## Expected Van der Pol results (seed 0, processor)

These settings reproduce the earlier experiments:

| Test | Earlier result |
|---|---|
| Chained error at 50 steps (`--task train`) | 0.0476 (3,286 parameters) — reproduced if within 0.043–0.052 |
| Model predictive control (`--task control`) | 100 of 100 at rest, tracking error +3% against the true equation, about 82 ms planning per step |

Planning time depends on the machine; the earlier number was measured on the home Ubuntu processor.

## Expected four-tank result (seed 0, processor)

| Test | Earlier result |
|---|---|
| Chained error at 50 steps (`--task train`) | 0.0023 (3,368 parameters) |
| Model predictive control (`--task control`) | first test, no earlier result |

---

## Branches

| Branch | What it holds |
|---|---|
| `main` (this one) | the Tether library and the system equations, nothing else |
| `experiments` | a copy of the library plus all research code (baselines, Mamba variants, ablations, diagnosis, control) and `run_all_experiments.sh`, which reruns every experiment of the paper |
| `testing` | a copy of `main` for trying changes before they go to `main` |

Every experiment is run on the `experiments` branch. Older branches are kept as tags (`archive/<name>`).
