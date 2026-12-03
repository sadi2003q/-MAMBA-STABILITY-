"""
Maths functions you can use inside YOUR equation file.

Why this file exists
--------------------
The library runs your equation in two different ways:
    1. with NumPy numbers  -> to simulate the system and make the training data
    2. with PyTorch numbers -> inside model predictive control, where the "true equation"
                               controller needs gradients
Plain arithmetic ( +  -  *  /  ** ) works for both automatically.
But functions such as sin, cos, exp or sqrt exist twice (numpy.sin and torch.sin).
The functions below look at the number they get and pick the right one for you.

Example (inside an equation.py file)
------------------------------------
    from tether import maths

    def equation(state, control):
        angle = state[0]
        speed = state[1]
        push = control[0]

        d_angle = speed
        d_speed = -9.81 * maths.sin(angle) + push

        return [d_angle, d_speed]

Van der Pol needs none of these, because it only uses + - and *.
"""

import numpy as np
import torch


def _is_torch(value):
    """True if `value` is a PyTorch tensor, False otherwise (NumPy number or plain Python number)."""
    return isinstance(value, torch.Tensor)


def sin(value):
    """
    Sine of `value` (in radians).

    Parameters
    ----------
    value : float, NumPy number or PyTorch tensor

    Returns
    -------
    The same kind of number as the input.

    Example
    -------
        maths.sin(0.0)   ->  0.0
    """
    if _is_torch(value):
        return torch.sin(value)
    return np.sin(value)


def cos(value):
    """
    Cosine of `value` (in radians).

    Example
    -------
        maths.cos(0.0)   ->  1.0
    """
    if _is_torch(value):
        return torch.cos(value)
    return np.cos(value)


def exp(value):
    """
    e to the power `value`.

    Example
    -------
        maths.exp(0.0)   ->  1.0
    """
    if _is_torch(value):
        return torch.exp(value)
    return np.exp(value)


def sqrt(value):
    """
    Square root of `value` (value must not be negative).

    Example
    -------
        maths.sqrt(4.0)  ->  2.0
    """
    if _is_torch(value):
        return torch.sqrt(value)
    return np.sqrt(value)


def sqrt_of_positive(value):
    """
    Square root of max(value, 0): negative values count as 0.

    Use it where a quantity can dip a hair below zero during a calculation, for example a water level
    inside the four-tank equation (outflow = a x sqrt(2 g level)).

    With PyTorch numbers (inside model predictive control) the value is kept at least 1e-12 instead of 0,
    because the slope of a square root at exactly 0 is infinite and would break the controller's gradient.
    The difference is far too small to matter.

    Example
    -------
        maths.sqrt_of_positive(4.0)    ->  2.0
        maths.sqrt_of_positive(-0.1)   ->  0.0
    """
    if _is_torch(value):
        return torch.sqrt(torch.clamp(value, min=1e-12))
    return np.sqrt(np.maximum(value, 0.0))


def tanh(value):
    """
    Hyperbolic tangent of `value` (a smooth S-shaped curve between -1 and 1).

    Example
    -------
        maths.tanh(0.0)  ->  0.0
    """
    if _is_torch(value):
        return torch.tanh(value)
    return np.tanh(value)


def absolute(value):
    """
    Size of `value` without its sign.

    Example
    -------
        maths.absolute(-3.0)  ->  3.0
    """
    if _is_torch(value):
        return torch.abs(value)
    return np.abs(value)
