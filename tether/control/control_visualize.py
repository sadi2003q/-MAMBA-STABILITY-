"""
Pictures of a control run, saved in the run folder's plots/ folder:

    1. paths.png              the path of each start in the plane of the first two states, one panel per controller
    2. first_start_over_time.png   the first starting point over time: every state, and the inputs
"""

import matplotlib

matplotlib.use("Agg")    # draw into files, never open a window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tether.control.control_report import CONTROLLER_LABELS  # noqa: E402


def plot_paths(runs, state_names, goal_state, path, how_many=20):
    """
    Paths of the first `how_many` starting points, first state against second state, one panel per controller.
    Skipped for a system with only one state.

    Parameters
    ----------
    runs : dict
        controller name -> result of run_closed_loop().
    state_names : list of str
    goal_state : list of float
    path : Path
    how_many : int
    """
    if len(state_names) < 2:
        return

    names = list(runs.keys())
    figure, panels = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), sharex=True, sharey=True)

    for panel, name in zip(panels, names):
        states = runs[name]["states"]
        number_to_draw = min(how_many, states.shape[0])

        # one line per starting point, with a black dot at its start
        for s in range(number_to_draw):
            panel.plot(states[s, :, 0], states[s, :, 1], linewidth=0.8)
            panel.plot(states[s, 0, 0], states[s, 0, 1], "o", markersize=3, color="black")

        panel.plot(goal_state[0], goal_state[1], "x", markersize=10, color="red", label="goal")
        panel.set_title(CONTROLLER_LABELS[name])
        panel.set_xlabel(state_names[0])
        panel.grid(alpha=0.3)

    panels[0].set_ylabel(state_names[1])
    panels[0].legend(loc="upper right")
    figure.suptitle(f"Paths from the first {how_many} starting points (black dot = start)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_first_start_over_time(runs, state_names, input_names, goal_state, time_step, path):
    """
    The first starting point over time: one panel per state, then one panel per input.

    Parameters
    ----------
    runs : dict
        controller name -> result of run_closed_loop().
    state_names, input_names : list of str
    goal_state : list of float
    time_step : float
    path : Path
    """
    number_of_panels = len(state_names) + len(input_names)
    figure, panels = plt.subplots(number_of_panels, 1, figsize=(9, 2.4 * number_of_panels), sharex=True)
    if number_of_panels == 1:
        panels = [panels]

    for name, run in runs.items():
        states = run["states"]
        inputs = run["inputs"]
        times_of_states = np.arange(states.shape[1]) * time_step
        times_of_inputs = np.arange(inputs.shape[1]) * time_step

        # one panel per state
        for i in range(len(state_names)):
            panels[i].plot(times_of_states, states[0, :, i], label=CONTROLLER_LABELS[name])

        # one panel per input
        for j in range(len(input_names)):
            panel = panels[len(state_names) + j]
            panel.step(times_of_inputs, inputs[0, :, j], where="post", label=CONTROLLER_LABELS[name])

    for i in range(len(state_names)):
        panels[i].axhline(goal_state[i], color="gray", linestyle="--", linewidth=0.8)
        panels[i].set_ylabel(state_names[i])
        panels[i].grid(alpha=0.3)
    for j in range(len(input_names)):
        panels[len(state_names) + j].set_ylabel(input_names[j])
        panels[len(state_names) + j].grid(alpha=0.3)

    panels[0].legend()
    panels[-1].set_xlabel("time (seconds)")
    figure.suptitle("First starting point over time")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
