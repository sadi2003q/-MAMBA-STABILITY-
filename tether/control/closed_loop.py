"""
Closed loop: the controller and the REAL system working together, step after step.

    real state  ->  controller plans  ->  first input  ->  real system moves one step  ->  ...

The "real system" is always your TRUE equation (simulated with NumPy, forward Euler, exactly as in the data).
The Tether controller never sees the true equation; the true-equation controller does.

Also here: the numbers that describe how well one run went.
"""

import time

import numpy as np
import torch

from tether.make_data import simulate_one_step


def run_closed_loop(controller, equation, time_step, starts, steps, number_of_inputs, device,
                    simulation=None, blow_up_limit=50.0, bar=None):
    """
    Run S systems at the same time, each from its own starting point.

    Parameters
    ----------
    controller : PredictiveController, or None for "no control" (all inputs 0)
    equation : function
        The TRUE equation (from equation.py): this is the real system.
    time_step : float
    starts : NumPy array [S, number_of_states]
        Starting states.
    steps : int
        Number of control steps.
    number_of_inputs : int
    device : torch.device
    simulation : dict or None
        How the real system is simulated (from read_simulation_settings()); None = forward Euler.
    blow_up_limit : float
        A system whose state goes beyond this size counts as "blew up" and is frozen.
    bar : tqdm progress bar or None
        Moved forward by 1 after every control step.

    Returns
    -------
    dict with
        "states"        NumPy [S, steps + 1, number_of_states]   (row 0 = start)
        "inputs"        NumPy [S, steps, number_of_inputs]       the input applied at each step
        "plan_seconds"  NumPy [steps]                            planning time at each step (all S together)
        "blew_up"       NumPy [S] of True/False

    Example
    -------
        run = run_closed_loop(controller, system.equation, 0.1, starts, 100, 1, torch.device("cpu"))
    """
    number_of_systems = starts.shape[0]
    number_of_states = starts.shape[1]

    # Step 1: tables that are filled in step by step
    states = np.zeros((number_of_systems, steps + 1, number_of_states))
    states[:, 0, :] = starts
    inputs = np.zeros((number_of_systems, steps, number_of_inputs))
    plan_seconds = np.zeros(steps)
    blew_up = np.zeros(number_of_systems, dtype=bool)

    # Step 2: no input before the first step
    previous_inputs = np.zeros((number_of_systems, number_of_inputs))

    # Step 3: forget any plan from an earlier run
    if controller is not None:
        controller.reset()

    # Step 4: the control loop
    for t in range(steps):
        current_states = states[:, t, :]

        # 4a: decide the inputs (and time the planning)
        if controller is None:
            inputs_now = np.zeros((number_of_systems, number_of_inputs))
        else:
            state_tensor = torch.tensor(current_states, dtype=torch.float32, device=device)
            previous_tensor = torch.tensor(previous_inputs, dtype=torch.float32, device=device)

            start_time = time.perf_counter()
            inputs_tensor = controller.solve(state_tensor, previous_tensor)
            end_time = time.perf_counter()

            plan_seconds[t] = end_time - start_time
            inputs_now = inputs_tensor.detach().cpu().numpy().astype(float)

        # 4b: the real systems move one step, one system at a time
        for s in range(number_of_systems):
            # a system that already blew up stays where it was (so nothing becomes "not a number")
            if blew_up[s]:
                states[s, t + 1, :] = states[s, t, :]
                continue

            control = []
            for j in range(number_of_inputs):
                control.append(float(inputs_now[s, j]))

            new_state = simulate_one_step(equation, states[s, t, :], control, time_step, simulation)

            # did it blow up? (not a number, or far outside the normal range)
            is_finite = bool(np.all(np.isfinite(new_state)))
            if is_finite:
                is_too_big = bool(np.max(np.abs(new_state)) > blow_up_limit)
            else:
                is_too_big = True

            if (not is_finite) or is_too_big:
                blew_up[s] = True
                states[s, t + 1, :] = states[s, t, :]
            else:
                states[s, t + 1, :] = new_state

        # 4c: remember the inputs for the next planning step
        inputs[:, t, :] = inputs_now
        previous_inputs = inputs_now

        if bar is not None:
            bar.update(1)

    result = {}
    result["states"] = states
    result["inputs"] = inputs
    result["plan_seconds"] = plan_seconds
    result["blew_up"] = blew_up
    return result


def run_metrics(states, inputs, blew_up, goal_state, scored_indices, time_step, rest_distance):
    """
    How well ONE run went (one system from one starting point).

    Parameters
    ----------
    states : NumPy [steps + 1, number_of_states]
    inputs : NumPy [steps, number_of_inputs]
    blew_up : bool
    goal_state : list of float
    scored_indices : list of int
        Which states are scored for "tracking error" (task.scored_state; position for Van der Pol,
        levels 1 and 2 for the four-tank system).
    time_step : float
    rest_distance : float
        "At rest" = distance to the goal (all states together) below this at the end.

    Returns
    -------
    dict with
        "tracking_error"  sum over time and over the scored states of (state - goal)^2  (smaller is better)
        "absolute_error"  sum over time and over the scored states of |state - goal|
        "input_energy"    sum over time of input^2                     (how hard the controller worked)
        "final_distance"  distance to the goal at the end (all states)
        "at_rest"         final_distance < rest_distance (and did not blow up)
        "settle_time"     seconds until the distance stays below 2 x rest_distance for good (NaN if never)
        "blew_up"
    """
    number_of_states = states.shape[1]

    # Step 1: errors from the goal, skipping the start (the controller cannot change it)
    errors_per_state = []
    for i in range(number_of_states):
        errors_per_state.append(states[1:, i] - goal_state[i])

    # Step 2: sums over time, added over the scored states
    tracking_error = 0.0
    absolute_error = 0.0
    for index in scored_indices:
        scored_errors = errors_per_state[index]
        tracking_error = tracking_error + float(np.sum(scored_errors * scored_errors))
        absolute_error = absolute_error + float(np.sum(np.abs(scored_errors)))
    input_energy = float(np.sum(inputs * inputs))

    # Step 3: distance to the goal at the last step (all states together)
    final_squared = 0.0
    for i in range(number_of_states):
        last_error = states[-1, i] - goal_state[i]
        if i == 0:
            final_squared = last_error ** 2
        else:
            final_squared = final_squared + last_error ** 2
    final_distance = float(np.sqrt(final_squared))
    at_rest = bool(final_distance < rest_distance) and not bool(blew_up)

    # Step 4: settle time: after which step does the distance stay below 2 x rest_distance?
    squared_distances = errors_per_state[0] ** 2
    for i in range(1, number_of_states):
        squared_distances = squared_distances + errors_per_state[i] ** 2
    distances = np.sqrt(squared_distances)

    outside = distances >= 2.0 * rest_distance
    if blew_up or outside[-1]:
        settle_time = float("nan")                      # never settled
    elif not np.any(outside):
        settle_time = time_step                         # inside from the very first step
    else:
        last_outside_index = int(np.max(np.where(outside)[0]))
        settle_time = (last_outside_index + 2) * time_step

    metrics = {}
    metrics["tracking_error"] = tracking_error
    metrics["absolute_error"] = absolute_error
    metrics["input_energy"] = input_energy
    metrics["final_distance"] = final_distance
    metrics["at_rest"] = at_rest
    metrics["settle_time"] = settle_time
    metrics["blew_up"] = bool(blew_up)
    return metrics
