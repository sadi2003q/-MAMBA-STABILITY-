"""
The cascaded tanks: the physics only (a SIMULATED version of the Schoukens and Noël benchmark).

Two water tanks stacked one above the other. A pump lifts water from a reservoir into the UPPER tank.
Water runs out of a small hole in the upper tank into the LOWER tank, and out of a small hole in the lower
tank back to the reservoir. Both tanks are open at the top: if a tank is full, extra water OVERFLOWS.
Part of the water overflowing from the upper tank lands in the lower tank; the rest is lost.

    d upper_level / dt = pump_inflow x (1 - upper_full)  -  k_upper x sqrt(upper_level)
    d lower_level / dt = lower_inflow x (1 - lower_full) -  k_lower x sqrt(lower_level)

    pump_inflow  = k_pump x pump                       (pump voltage -> water flow)
    lower_inflow = k_middle x sqrt(upper_level) + overflow_share x pump_inflow x upper_full
    upper_full, lower_full = 0 while a tank is below the top, rising quickly to 1 when the water reaches the
                             top (a steep S-shaped curve, see full_switch below)

The square roots are the "soft" nonlinearity (Torricelli's law: water leaves faster when the tank is fuller).
The overflow is the "hard" nonlinearity. Together they are what makes this benchmark well known.

Model shape: Schoukens and Noël (2017), "Three benchmarks addressing open challenges in nonlinear system
identification" (IFAC World Congress); data set Schoukens, Mattson, Wigren and Noël, 4TU.ResearchData,
doi 10.4121/12960104. Their paper gives the square-root equations only and treats the overflow as a
disturbance; it gives no parameter values.

Units: levels and pump in VOLTS (the benchmark records raw sensor and pump voltages, 0 to 10), time in seconds.

OUR OWN CHOICES (to disclose): every number below. They were picked (4 Dec 2026, a check of this equation
only, no training) so that the simulated tanks look like the benchmark: tank time constants of about one
minute, levels between about 3 and 10 volts, and the upper tank overflowing in about 2% of the samples.

Why the overflow is a steep S-curve and not "if level > 10":
    the library rule is no if / else on states (model predictive control needs smooth equations).
    maths.tanh gives an S-curve that is almost a switch but still smooth.

What this is NOT: the real measured benchmark data (1,024 measured samples per record). Testing on the real
data needs a data loader in the Tether library, which is frozen; that is a separate step.
"""

from tether import maths

# Step 1: names of the state variables and the control input
state_names = ["upper_level", "lower_level"]
input_names = ["pump"]

# Step 2: fixed numbers in the equation (all our own choices, see above)
k_pump = 0.03            # pump voltage -> inflow (volts of level per second, per volt of pump)
k_upper = 0.06           # outflow of the upper tank: k_upper x sqrt(upper_level)
k_middle = 0.06          # inflow of the lower tank from the upper tank's hole
k_lower = 0.055          # outflow of the lower tank: k_lower x sqrt(lower_level)
tank_top = 10.0          # a tank is full at 10 volts
switch_width = 0.1       # how sharp the overflow switch is (volts); smaller = sharper
overflow_share = 0.5     # share of the upper tank's overflow that lands in the lower tank


# Step 3: a helper for the overflow
def full_switch(level):
    """
    About 0 when the level is below the top of the tank, about 1 when it is at or above the top.

    A smooth S-curve:  0.5 x (1 + tanh((level - tank_top) / (2 x switch_width)))
    (this is the logistic curve written with tanh, which maths provides).

    Example
    -------
        full_switch(5.0)    # about 0.0  (half-full tank, no overflow)
        full_switch(10.0)   # exactly 0.5 (right at the top)
        full_switch(10.5)   # about 0.99 (overflowing)
    """
    distance_above_top = level - tank_top
    return 0.5 * (1.0 + maths.tanh(distance_above_top / (2.0 * switch_width)))


# Step 4: the equation itself
def equation(state, control):
    """
    Rates of change of the two water levels.

    Parameters
    ----------
    state : list  [upper_level, lower_level]   (volts)
    control : list  [pump]                     (volts)

    Returns
    -------
    list  [d upper_level / dt, d lower_level / dt]   (volts per second)

    Example
    -------
        equation([5.0, 5.0], [5.0])
    """
    upper_level = state[0]
    lower_level = state[1]
    pump = control[0]

    # Part A: water the pump brings in
    pump_inflow = k_pump * pump

    # Part B: how full each tank is (0 = room left, 1 = overflowing)
    upper_full = full_switch(upper_level)
    lower_full = full_switch(lower_level)

    # Part C: water running out of the holes (Torricelli's law)
    upper_outflow = k_upper * maths.sqrt_of_positive(upper_level)
    lower_outflow = k_lower * maths.sqrt_of_positive(lower_level)

    # Part D: water reaching the lower tank: from the upper hole, plus part of the upper overflow
    from_upper_hole = k_middle * maths.sqrt_of_positive(upper_level)
    from_upper_overflow = overflow_share * pump_inflow * upper_full
    lower_inflow = from_upper_hole + from_upper_overflow

    # Part E: rate of change = water kept - water out
    d_upper_level = pump_inflow * (1.0 - upper_full) - upper_outflow
    d_lower_level = lower_inflow * (1.0 - lower_full) - lower_outflow

    return [d_upper_level, d_lower_level]
