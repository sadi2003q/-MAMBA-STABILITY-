"""
The four-tank (quadruple-tank) process: the physics only.

Four water tanks: tanks 3 and 4 sit above tanks 1 and 2 and drain into them. Two pumps feed the tanks;
each pump's flow is split by a valve between a lower tank and an upper tank:
    pump 1  ->  a share gamma_a to tank 1,  the rest (1 - gamma_a) to tank 4
    pump 2  ->  a share gamma_b to tank 2,  the rest (1 - gamma_b) to tank 3

    d level_1 / dt = - outflow_1 + outflow_3 + gamma_a       x k x pump_1
    d level_2 / dt = - outflow_2 + outflow_4 + gamma_b       x k x pump_2
    d level_3 / dt = - outflow_3             + (1 - gamma_b) x k x pump_2
    d level_4 / dt = - outflow_4             + (1 - gamma_a) x k x pump_1

    outflow_i = a_i / Sc x sqrt(2 g level_i)      (water leaving tank i through its hole, Torricelli's law)
    k         = 1 / (3600 Sc)                     (pump flow in cubic metres per HOUR -> level change per second)

Units: levels in metres, pump flows in cubic metres per hour (0 to 4), time in seconds.

Numbers from Cevaal, de Jong and Lazar (2026), Section VI.B, Equation 33 and Table 5 (from Blaud et al., 2022):
    Sc = 0.06 square metres (tank cross-section)
    a  = 1.31e-4, 1.51e-4, 9.27e-5, 8.82e-5 square metres (outlet holes)
    gamma_a = 0.3, gamma_b = 0.4, g = 9.81

A level cannot be negative: maths.sqrt_of_positive treats a level a hair below zero as zero, and
config.yaml keeps every level at or above 0 after each simulation step (simulation.lower_limits).
"""

from tether import maths

# Step 1: names of the state variables and the control inputs
state_names = ["level_1", "level_2", "level_3", "level_4"]
input_names = ["pump_1", "pump_2"]

# Step 2: fixed numbers in the equation
Sc = 0.06            # tank cross-section (square metres)
a1 = 1.31e-4         # outlet hole of tank 1 (square metres)
a2 = 1.51e-4         # outlet hole of tank 2
a3 = 9.27e-5         # outlet hole of tank 3
a4 = 8.82e-5         # outlet hole of tank 4
gamma_a = 0.3        # share of pump 1 that goes to tank 1
gamma_b = 0.4        # share of pump 2 that goes to tank 2
g = 9.81             # gravity (metres per second squared)
k = 1.0 / (3600.0 * Sc)


# Step 3: the equation itself
def equation(state, control):
    """
    Rates of change of the four water levels.

    Parameters
    ----------
    state : list  [level_1, level_2, level_3, level_4]   (metres)
    control : list  [pump_1, pump_2]                      (cubic metres per hour)

    Returns
    -------
    list  [d level_1 / dt, d level_2 / dt, d level_3 / dt, d level_4 / dt]   (metres per second)

    Example
    -------
        equation([0.5, 0.5, 0.5, 0.5], [2.0, 2.0])
    """
    level_1 = state[0]
    level_2 = state[1]
    level_3 = state[2]
    level_4 = state[3]
    pump_1 = control[0]
    pump_2 = control[1]

    # Part A: water leaving each tank through its hole
    outflow_1 = a1 * maths.sqrt_of_positive(2.0 * g * level_1) / Sc
    outflow_2 = a2 * maths.sqrt_of_positive(2.0 * g * level_2) / Sc
    outflow_3 = a3 * maths.sqrt_of_positive(2.0 * g * level_3) / Sc
    outflow_4 = a4 * maths.sqrt_of_positive(2.0 * g * level_4) / Sc

    # Part B: rate of change of each level = water in - water out
    d_level_1 = -outflow_1 + outflow_3 + gamma_a * k * pump_1
    d_level_2 = -outflow_2 + outflow_4 + gamma_b * k * pump_2
    d_level_3 = -outflow_3 + (1.0 - gamma_b) * k * pump_2
    d_level_4 = -outflow_4 + (1.0 - gamma_a) * k * pump_1

    return [d_level_1, d_level_2, d_level_3, d_level_4]
