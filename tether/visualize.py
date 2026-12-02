"""
Pictures: the true system (from your equation) next to Tether's chained prediction.

Pictures saved in the run folder's plots/ folder:
    1. true_vs_predicted_over_time.png   every state over time: true path (solid) and Tether (dashed)
    2. phase_picture.png                 first state against second state: the shape of the motion
    3. error_vs_step.png                 how the error grows with the number of chained steps
    4. training_curves.png               training and validation loss per epoch, and the chain length
"""

import matplotlib

matplotlib.use("Agg")    # draw into files, never open a window (needed on Kaggle and servers)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_true_vs_predicted_over_time(example, state_names, time_step, path):
    """
    One panel per state: the true path and Tether's chained prediction, over time.

    Parameters
    ----------
    example : dict
        From example_prediction(): "true_states", "predicted_states" (both [steps + 1, number_of_states]).
    state_names : list of str
    time_step : float
    path : Path

    Example
    -------
        plot_true_vs_predicted_over_time(example, ["position", "velocity"], 0.1, plots / "over_time.png")
    """
    true_states = example["true_states"]
    predicted_states = example["predicted_states"]
    number_of_states = len(state_names)
    steps = true_states.shape[0]
    times = np.arange(steps) * time_step

    # Step 1: one panel per state, stacked on top of each other
    figure, panels = plt.subplots(number_of_states, 1, figsize=(9, 2.8 * number_of_states), sharex=True)
    if number_of_states == 1:
        panels = [panels]

    # Step 2: draw each state
    for index in range(number_of_states):
        panel = panels[index]
        panel.plot(times, true_states[:, index], color="black", linewidth=1.6, label="true system")
        panel.plot(times, predicted_states[:, index], color="tab:orange", linewidth=1.6, linestyle="--",
                   label="Tether (chained)")
        panel.set_ylabel(state_names[index])
        panel.grid(alpha=0.3)

    panels[0].legend(loc="upper right")
    panels[-1].set_xlabel("time (seconds)")
    figure.suptitle(f"True system and Tether's chained prediction, {steps - 1} steps from the same start")

    # Step 3: save
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_phase_picture(example, state_names, path):
    """
    The first state against the second state (for Van der Pol: position against velocity).
    Shows whether Tether keeps the SHAPE of the motion. Skipped for a system with only one state.

    Parameters
    ----------
    example : dict
        From example_prediction().
    state_names : list of str
    path : Path
    """
    if len(state_names) < 2:
        return

    true_states = example["true_states"]
    predicted_states = example["predicted_states"]

    figure, panel = plt.subplots(figsize=(6, 5.5))
    panel.plot(true_states[:, 0], true_states[:, 1], color="black", linewidth=1.6, label="true system")
    panel.plot(predicted_states[:, 0], predicted_states[:, 1], color="tab:orange", linewidth=1.6,
               linestyle="--", label="Tether (chained)")
    panel.plot(true_states[0, 0], true_states[0, 1], "o", color="black", markersize=6, label="start")
    panel.set_xlabel(state_names[0])
    panel.set_ylabel(state_names[1])
    panel.grid(alpha=0.3)
    panel.legend()
    panel.set_title("Phase picture: the shape of the motion")

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_error_vs_step(horizon_results, horizon_final, path):
    """
    Error at every step of the LONGEST tested horizon, with the tested horizons marked
    and the trained horizon shaded.

    Parameters
    ----------
    horizon_results : list of dict
        From test_horizons().
    horizon_final : int
        The longest chain used in training.
    path : Path
    """
    # Step 1: the longest tested horizon
    longest = horizon_results[0]
    for result in horizon_results:
        if result["horizon"] > longest["horizon"]:
            longest = result

    errors = np.array(longest["error_per_step"])
    step_numbers = np.arange(1, len(errors) + 1)

    # Step 2: the curve
    figure, panel = plt.subplots(figsize=(9, 4.5))
    panel.plot(step_numbers, errors, color="tab:orange", linewidth=1.8, label="Tether, error at each step")

    # Step 3: shade the steps covered by training
    panel.axvspan(1, horizon_final, color="tab:blue", alpha=0.08,
                  label=f"trained up to {horizon_final} steps")

    # Step 4: mark every tested horizon
    for result in horizon_results:
        step = result["horizon"]
        if step <= len(errors):
            panel.axvline(step, color="gray", linestyle=":", linewidth=0.8)
            panel.plot(step, errors[step - 1], "o", color="black", markersize=4)
            panel.annotate(f"{errors[step - 1]:.3g}", (step, errors[step - 1]), textcoords="offset points",
                           xytext=(4, 6), fontsize=8)

    panel.set_xlabel("chained steps ahead")
    panel.set_ylabel("root-mean-square error (physical units)")
    panel.set_title("How the error grows with the number of chained steps")
    panel.grid(alpha=0.3)
    panel.legend(loc="upper left")

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_training_curves(rows, path):
    """
    Training loss and validation loss per epoch (log scale), and the chain length per epoch.

    Parameters
    ----------
    rows : list of dict
        From train_tether()'s record["rows"].
    path : Path
    """
    if len(rows) == 0:
        return

    # Step 1: pull the columns out of the rows
    epochs = []
    train_losses = []
    validation_losses = []
    chain_lengths = []
    for row in rows:
        epochs.append(row["epoch"])
        train_losses.append(row["train_loss"])
        validation_losses.append(row["validation_loss"])
        chain_lengths.append(row["chain_length"])

    # Step 2: two panels: losses on top, chain length below
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1]})

    top.plot(epochs, train_losses, label="training loss (chained + one-step)")
    top.plot(epochs, validation_losses, label="validation loss (full-horizon chained)")
    top.set_yscale("log")
    top.set_ylabel("loss (normalised units)")
    top.grid(alpha=0.3)
    top.legend()

    bottom.step(epochs, chain_lengths, where="mid", color="tab:green")
    bottom.set_ylabel("chain length")
    bottom.set_xlabel("epoch")
    bottom.grid(alpha=0.3)

    figure.suptitle("Progressive Horizon Training")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
