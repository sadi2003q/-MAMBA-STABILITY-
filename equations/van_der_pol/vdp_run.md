# Van der Pol oscillator: the 6 runs

Run them one at a time, Run 1 first (predict and control use the newest trained model).
On Kaggle: use `/kaggle/working/-MAMBA-STABILITY-/run.py` as the path and put `!` before `python`.

```bash
# Run 1: train (also tests at 10, 20, 50 and 100 steps)
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task train \
    --device cpu \
    --quick no

# Run 2: predict on new test data, seed 777
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777

# Run 3: predict on new test data, seed 778
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 778

# Run 4: predict on new test data, seed 779
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 779

# Run 5: predict with an input signal never seen in training (chirp)
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task predict \
    --device cpu \
    --quick no \
    --new-test-data yes \
    --test-seed 777 \
    --input-signal chirp

# Run 6: model predictive control
python ~/Coding/mamba-stability/run.py \
    --system van_der_pol \
    --task control \
    --device cpu \
    --quick no
```
