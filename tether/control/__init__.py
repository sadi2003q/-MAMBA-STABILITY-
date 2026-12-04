"""
Model predictive control with Tether.

    predictors.py         the true-equation predictor and the Tether predictor
    controller.py         the planner (cost, solver, offset-free correction)
    closed_loop.py        runs a controller on the real system, step by step
    control_report.py     medians, pass rules, plain-language summary
    control_visualize.py  pictures
    control_pipeline.py   the whole control task in one function: control_system()
"""
