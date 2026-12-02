"""
The controlled Van der Pol oscillator: the physics only.

    d position / dt  =  velocity
    d velocity / dt  =  mu x (1 - position^2) x velocity  -  position  +  push

mu = 1.0, as in Cevaal, de Jong and Lazar (2026).

How to write an equation file for a NEW system
-----------------------------------------------
1. state_names : one name per state variable, in order
2. input_names : one name per control input, in order
3. any fixed numbers (here: mu)
4. def equation(state, control):  return one RATE OF CHANGE per state, in the same order as state_names

Rules for the equation function:
    - state[0], state[1], ... are the states in the order of state_names
    - control[0], ... are the inputs in the order of input_names
    - use only  +  -  *  /  **  for maths. For sin, cos, exp, sqrt, tanh, absolute value use
      `from tether import maths` and then maths.sin(...), maths.sqrt(...) and so on
      (the library runs your equation with NumPy numbers AND with PyTorch numbers, and maths.* works for both)
    - do not use if / else on the state values (control needs smooth equations)

Everything else (time step, ranges, training knobs) goes in config.yaml.
"""

# Step 1: names of the state variables and the control input
state_names = ["position", "velocity"]
input_names = ["push"]

# Step 2: fixed numbers in the equation
mu = 1.0


# Step 3: the equation itself
def equation(state, control):
    """
    Rates of change of the Van der Pol oscillator.

    Parameters
    ----------
    state : list  [position, velocity]
    control : list  [push]

    Returns
    -------
    list  [d position / dt, d velocity / dt]

    Example
    -------
        equation([1.0, 0.0], [0.0])     # [0.0, -1.0]
    """
    position = state[0]
    velocity = state[1]
    push = control[0]

    # position * position (not position ** 2) keeps the numbers bit-for-bit equal to the earlier experiments
    d_position = velocity
    d_velocity = mu * (1.0 - position * position) * velocity - position + push

    return [d_position, d_velocity]
