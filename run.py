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
    --new-test-data yes (predict only) yes = test on a BRAND-NEW trajectory, no = the usual test trajectory.
                        Default: `use` in prediction.new_test_data of config.yaml
    --test-seed 778     (predict only) seed of the brand-new trajectory. Default: `seed` in config.yaml
    --start-seed 777    (control only) seed of the random starting points: a new seed = new starting points.
                        Default: `start_seed` in control.yaml
    --input-signal TYPE multisine | step_and_hold | binary_switching | chirp | random_each_step | custom
                        train: the input signal of the training data.
                        predict (with --new-test-data yes): the input signal of the brand-new trajectory.
                        Default: data.input_signal.type in config.yaml
    --simulation-method euler | midpoint | heun | runge_kutta_3 | runge_kutta_4
                        how the true system is stepped forward in time (see tether/simulation_methods.py).
                        train: ALL the data of this run (saved with the model).
                        predict: the test trajectory only (same start, same inputs; training data unchanged).
                        control: the "real" system and the true-equation controller.
                        Default: simulation.method in config.yaml (train) or the method the model was
                        trained with (predict, control)

Example: test the newest model on three brand-new trajectories, one after another:

    python run.py --system van_der_pol --task predict --new-test-data yes --test-seed 777
    python run.py --system van_der_pol --task predict --new-test-data yes --test-seed 778
    python run.py --system van_der_pol --task predict --new-test-data yes --test-seed 779

Example: train with another simulation method (Heun) instead of the one in config.yaml:

    python run.py --system van_der_pol --task train --simulation-method heun

Example: control from three sets of brand-new starting points:

    python run.py --system van_der_pol --task control --start-seed 777
    python run.py --system van_der_pol --task control --start-seed 778
    python run.py --system van_der_pol --task control --start-seed 779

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
from tether.input_signals import SIGNAL_TYPES  # noqa: E402
from tether.simulation_methods import SIMULATION_METHODS  # noqa: E402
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
    parser.add_argument("--new-test-data", type=yes_or_no, default=None,
                        help="predict only: yes = test on a brand-new trajectory (default: from config.yaml)")
    parser.add_argument("--test-seed", type=int, default=None,
                        help="predict only: seed of the brand-new trajectory (default: from config.yaml)")
    parser.add_argument("--start-seed", type=int, default=None,
                        help="control only: seed of the random starting points (default: from control.yaml)")
    parser.add_argument("--input-signal", default=None, choices=SIGNAL_TYPES,
                        help="train: input signal of the training data; predict with --new-test-data yes: "
                             "input signal of the brand-new trajectory (default: from config.yaml)")
    parser.add_argument("--simulation-method", default=None, choices=SIMULATION_METHODS,
                        help="how the true system is simulated: euler, midpoint, heun, runge_kutta_3 or "
                             "runge_kutta_4 (default: from config.yaml / the trained model)")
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

    # Step 2b: the new-test-data options only make sense for --task predict
    if options.task != "predict":
        if options.new_test_data is not None or options.test_seed is not None:
            print("Note: --new-test-data and --test-seed are used by --task predict only; ignored here.")

    # Step 2b (continued): the start seed only makes sense for --task control
    if options.task != "control" and options.start_seed is not None:
        print("Note: --start-seed is used by --task control only; ignored here.")

    # Step 2c: control makes no training data, so it has no input signal
    if options.task == "control" and options.input_signal is not None:
        print("Note: --input-signal is used by --task train and --task predict only; ignored here.")

    # Step 3: run the chosen task
    if options.task == "train":
        train_system(system_folder, results_root=results_root, device_name=options.device, quick=options.quick,
                     input_signal=options.input_signal, simulation_method=options.simulation_method)

    if options.task == "predict":
        predict_system(system_folder, results_root=results_root, model_path=options.model,
                       device_name=options.device, quick=options.quick,
                       new_test_data=options.new_test_data, test_seed=options.test_seed,
                       input_signal=options.input_signal, simulation_method=options.simulation_method)

    if options.task == "control":
        if options.device is None:
            device_name = "cpu"
        else:
            device_name = options.device
        control_system(system_folder, results_root=results_root, model_path=options.model,
                       device_name=device_name, quick=options.quick, start_seed=options.start_seed,
                       simulation_method=options.simulation_method)


if __name__ == "__main__":
    main()
