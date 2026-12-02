"""
Tether: chained prediction for controlled dynamical systems.

You write two files for your system (equations/<your_system>/):
    equation.py    the physics
    config.yaml    the knobs
(and control.yaml if you also want model predictive control)

The library does the rest: makes the data from your equation, trains Tether with
Progressive Horizon Training, tests it at every horizon, and draws the pictures.

Quick start (from Python):

    from tether import train_system, control_system

    train_system("equations/van_der_pol")
    control_system("equations/van_der_pol")

Or from the command line: see run.py.
"""

from tether.pipeline import train_system
from tether.control.control_pipeline import control_system

__all__ = ["train_system", "control_system"]
