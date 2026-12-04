"""
The five ways to simulate the true system one small step forward.

Your equation.py gives the RATE OF CHANGE of every state ("how fast is each state moving right now?").
To get the state a moment later we must step forward in time. All five methods below do that with a
fixed small step h; they differ in how many times they look at the rate of change inside that step:

    method          slopes per small step   accuracy (order)   in short
    --------------  ----------------------  -----------------  ----------------------------------------------
    euler           1                       1                  walk straight along the slope at the start
    midpoint        2                       2                  use the slope found half-way through the step
    heun            2                       2                  average the slopes at the start and at the end
    runge_kutta_3   3                       3                  Kutta's third-order method
    runge_kutta_4   4                       4                  the classic fourth-order Runge-Kutta method

"Order" says how fast the error shrinks when h gets smaller: halving h makes the error of an order-p method
about 2^p times smaller (Euler: 2x, Runge-Kutta 4: 16x). More slopes = more accurate, but slower.
These are the standard fixed-step methods found in ordinary-differential-equation libraries
(for example torchdiffeq and DifferentialEquations.jl).

Choose one in config.yaml:

    simulation:
      method: runge_kutta_4
      substeps: 10

or for one run from the command line:  --simulation-method heun

Every function here works with NumPy arrays (making the data) AND with PyTorch tensors (the true-equation
controller), because it only uses  +  and  number x array.

Example
-------
    from tether.simulation_methods import one_small_step

    def rate(state):
        return -state                 # a state that decays: d state / dt = - state

    next_state = one_small_step("heun", rate, np.array([1.0]), 0.1)
"""

# The names users can write in config.yaml or after --simulation-method
SIMULATION_METHODS = ["euler", "midpoint", "heun", "runge_kutta_3", "runge_kutta_4"]


# ==========================================================================================================
# The five methods. Each one takes:
#     rate  : a function  rate(state) -> rate of change of every state (same shape as state)
#     state : the state at the start of the small step
#     h     : the size of the small step (seconds)
# and returns the state at the end of the small step.
# ==========================================================================================================
def euler_step(rate, state, h):
    """
    Forward Euler: one slope, taken at the start.

        k1   = rate(state)
        next = state + h x k1
    """
    k1 = rate(state)
    next_state = state + h * k1
    return next_state


def midpoint_step(rate, state, h):
    """
    Midpoint method: walk half a step, measure the slope there, then use that slope for the whole step.

        k1   = rate(state)
        k2   = rate(state + h/2 x k1)        the slope half-way through
        next = state + h x k2
    """
    k1 = rate(state)
    k2 = rate(state + 0.5 * h * k1)
    next_state = state + h * k2
    return next_state


def heun_step(rate, state, h):
    """
    Heun's method (also called improved Euler): try a full Euler step, measure the slope at its end, then
    use the average of the start slope and the end slope.

        k1   = rate(state)
        k2   = rate(state + h x k1)          the slope at the end of a trial Euler step
        next = state + h/2 x (k1 + k2)
    """
    k1 = rate(state)
    k2 = rate(state + h * k1)
    slope_sum = k1 + k2
    next_state = state + h / 2.0 * slope_sum
    return next_state


def runge_kutta_3_step(rate, state, h):
    """
    Kutta's third-order Runge-Kutta method: three slopes.

        k1   = rate(state)
        k2   = rate(state + h/2 x k1)
        k3   = rate(state - h x k1 + 2 h x k2)
        next = state + h/6 x (k1 + 4 k2 + k3)
    """
    k1 = rate(state)
    k2 = rate(state + 0.5 * h * k1)
    k3 = rate(state - h * k1 + 2.0 * h * k2)
    weighted_sum = k1 + 4 * k2 + k3
    next_state = state + h / 6.0 * weighted_sum
    return next_state


def runge_kutta_4_step(rate, state, h):
    """
    The classic fourth-order Runge-Kutta method: four slopes.

        k1   = rate(state)
        k2   = rate(state + h/2 x k1)
        k3   = rate(state + h/2 x k2)
        k4   = rate(state + h x k3)
        next = state + h/6 x (k1 + 2 k2 + 2 k3 + k4)

    (Written in exactly the same order as before this file existed, so earlier results reproduce exactly.)
    """
    k1 = rate(state)
    k2 = rate(state + 0.5 * h * k1)
    k3 = rate(state + 0.5 * h * k2)
    k4 = rate(state + h * k3)
    weighted_sum = k1 + 2 * k2 + 2 * k3 + k4
    next_state = state + h / 6.0 * weighted_sum
    return next_state


# ==========================================================================================================
# Pick the method by its name
# ==========================================================================================================
def one_small_step(method, rate, state, h):
    """
    Move `state` forward by one small step h with the chosen method.

    Parameters
    ----------
    method : str
        One of SIMULATION_METHODS.
    rate : function
        rate(state) -> rate of change of every state (same shape as state).
    state : NumPy array or PyTorch tensor
    h : float
        Size of the small step, in seconds.

    Returns
    -------
    The state after the small step (same kind as the input).

    Example
    -------
        next_state = one_small_step("runge_kutta_4", rate, state, 0.01)
    """
    if method == "euler":
        return euler_step(rate, state, h)
    if method == "midpoint":
        return midpoint_step(rate, state, h)
    if method == "heun":
        return heun_step(rate, state, h)
    if method == "runge_kutta_3":
        return runge_kutta_3_step(rate, state, h)
    if method == "runge_kutta_4":
        return runge_kutta_4_step(rate, state, h)

    raise ValueError(f"Unknown simulation method '{method}'. Choose one of {SIMULATION_METHODS}.")
