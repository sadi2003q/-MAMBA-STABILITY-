"""
STARTING FILE — train Tether on a system, or use it for model predictive control.

Train (makes data from equation.py, trains, tests at every horizon, draws pictures):

    python run.py \
        --system van_der_pol \
        --task train

Prediction test only, with an already trained model (no training; uses the newest trained model):

    python run.py \
        --system van_der_pol \
        --task predict

Model predictive control (uses the newest trained model of that system):

    python run.py \
        --system van_der_pol \
        --task control

Options
-------
    --system NAME       a folder inside equations/ (for example van_der_pol)
    --task train        train a NEW model, then test it (old models are kept)
    --task predict      load a trained model and run only the prediction test (horizons from config.yaml)
    --task control      model predictive control with a trained model
    --model PATH        (predict and control) a specific model.pt; default = the newest training run
    --device cpu        cpu | cuda | auto. Train and predict default: `device` in config.yaml.
                        Control default: cpu
    --quick no          yes = code check only (very small run, a minute or two). Never read its numbers.

Results are written to results/<system>/training/<date_time>/, results/<system>/predict/<date_time>/
or results/<system>/control/<date_time>/.
The paths work from any folder, so on Kaggle you can run:

    python /kaggle/working/-MAMBA-STABILITY-/run.py \
        --system van_der_pol \
        --task train
"""

import argparse
import sys
from pathlib import Path

# Step 0: the folder this file is in (the repository), so `import tether` works from anywhere
REPOSITORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY))

from tether.control.control_pipeline import control_system  # noqa: E402
from tether.pipeline import predict_system, train_system  # noqa: E402


def yes_or_no(text):
    """
    Turn "yes" / "no" from the command line into True / False.

    Example
    -------
        yes_or_no("yes")    # True
    """
    text = str(text).strip().lower()
    if text in ["yes", "y", "true", "1"]:
        return True
    if text in ["no", "n", "false", "0"]:
        return False
    raise argparse.ArgumentTypeError(f"Please write yes or no (got '{text}').")


def read_command_line():
    """Read the options given on the command line."""
    parser = argparse.ArgumentParser(description="Tether: chained prediction and model predictive control.")
    parser.add_argument("--system", required=True, help="folder name inside equations/, e.g. van_der_pol")
    parser.add_argument("--task", required=True, choices=["train", "predict", "control"],
                        help="train, predict or control")
    parser.add_argument("--model", default=None,
                        help="predict and control: path to a model.pt (default: the newest trained model)")
    parser.add_argument("--device", default=None, help="cpu | cuda | auto")
    parser.add_argument("--quick", type=yes_or_no, default=False, help="yes = code check only (default no)")
    return parser.parse_args()


def main():
    # Step 1: the options
    options = read_command_line()

    # Step 2: where the system files and the results live (always inside the repository)
    system_folder = REPOSITORY / "equations" / options.system
    results_root = REPOSITORY / "results"

    if not system_folder.is_dir():
        known = []
        for folder in sorted((REPOSITORY / "equations").iterdir()):
            if folder.is_dir():
                known.append(folder.name)
        print(f"No system called '{options.system}'. Known systems: {known}")
        sys.exit(1)

    # Step 3: run the chosen task
    if options.task == "train":
        train_system(system_folder, results_root=results_root, device_name=options.device, quick=options.quick)

    if options.task == "predict":
        predict_system(system_folder, results_root=results_root, model_path=options.model,
                       device_name=options.device, quick=options.quick)

    if options.task == "control":
        if options.device is None:
            device_name = "cpu"
        else:
            device_name = options.device
        control_system(system_folder, results_root=results_root, model_path=options.model,
                       device_name=device_name, quick=options.quick)


if __name__ == "__main__":
    main()
