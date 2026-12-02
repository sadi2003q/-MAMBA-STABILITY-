"""
Tether: chained prediction for controlled dynamical systems.

You write two files for your system (equations/<your_system>/):
    equation.py    the physics
    config.yaml    the knobs
(and control.yaml if you also want model predictive control)

The library does the rest: makes the data from your equation, trains Tether with
Progressive Horizon Training, tests it at every horizon, and draws the pictures.

Quick start (from Python):

    from tether import train_system, predict_system, control_system

    train_system("equations/van_der_pol")       # train a new model, then test it
    predict_system("equations/van_der_pol")     # test the newest trained model again (no training)
    control_system("equations/van_der_pol")     # model predictive control with the newest trained model

Or from the command line: see run.py.
"""

from tether.pipeline import predict_system, train_system
from tether.control.control_pipeline import control_system

__all__ = ["train_system", "predict_system", "control_system"]
