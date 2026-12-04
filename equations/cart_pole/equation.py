"""
The cart-pole: the physics only.

A cart rolls left and right on a straight track. A pole is hinged on top of the cart and can swing all the way
round. A push (a sideways force on the cart) is the only control input. The pole standing straight UP is an
UNSTABLE resting point: the smallest tilt makes it fall unless the cart moves under it. That is why this
system is in the paper (the other systems settle down by themselves).

How the pole angle is stored
----------------------------
The angle itself is NOT a state. Instead the state holds the sine and the cosine of the angle
(angle 0 = pole straight up):

    pole_sin = sin(angle)        0 when upright, 0 when hanging down
    pole_cos = cos(angle)        +1 when upright, -1 when hanging down

Why: during data making the pole swings over the top many times. A plain angle would keep growing
(2 pi, 4 pi, 6 pi, ...), and a test trajectory would reach angles the model never saw. Sine and cosine always
stay between -1 and +1, whatever the pole does. The DeepMind Control Suite cart-pole (Tassa et al., 2018)
gives its learners the pole angle in the same way.

Their rates of change come from the chain rule:

    d pole_sin / dt =  cos(angle) x pole_speed
    d pole_cos / dt = -sin(angle) x pole_speed

The equation first rescales (pole_sin, pole_cos) to length exactly 1, so a starting point whose sine and
cosine were drawn separately (and so do not sit exactly on the circle) still behaves as a correct cart-pole.

The motion (Florian, 2007, "Correct equations for the dynamics of the cart-pole system"; the same equations
as the OpenAI Gym cart-pole, plus smooth friction on the cart and on the hinge):

    common      = (push - cart_friction x cart_velocity + m x l x pole_speed^2 x sin) / (M + m)
    pole_accel  = (g x sin - cos x common - hinge_friction x pole_speed / (m x l))
                  / (l x (4/3 - m x cos^2 / (M + m)))
    cart_accel  = common - m x l x pole_accel x cos / (M + m)

Numbers: cart mass M = 1.0 kg, pole mass m = 0.1 kg, half pole length l = 0.5 m, g = 9.81 (OpenAI Gym values).
OUR OWN CHOICES (to disclose): smooth (viscous) friction 2.0 on the cart and 0.01 on the hinge. The cart
friction keeps the cart on a bounded stretch of track while random pushes make the training data
(checked on 4 Dec 2026: the cart stayed within about -7 m .. +7 m over 40,000 steps).
"""

from tether import maths

# Step 1: names of the state variables and the control input
state_names = ["cart_position", "cart_velocity", "pole_sin", "pole_cos", "pole_speed"]
input_names = ["push"]

# Step 2: fixed numbers in the equation
cart_mass = 1.0          # M, kilograms
pole_mass = 0.1          # m, kilograms
half_length = 0.5        # l, metres (from the hinge to the middle of the pole)
g = 9.81                 # gravity, metres per second squared
cart_friction = 2.0      # newton-seconds per metre (our choice, keeps the cart on the track)
hinge_friction = 0.01    # newton-metre-seconds (our choice, a little damping in the hinge)


# Step 3: the equation itself
def equation(state, control):
    """
    Rates of change of the cart-pole.

    Parameters
    ----------
    state : list  [cart_position, cart_velocity, pole_sin, pole_cos, pole_speed]
            (metres, metres per second, -, -, radians per second)
    control : list  [push]   (newtons; positive pushes the cart to the right)

    Returns
    -------
    list  [d cart_position / dt, d cart_velocity / dt, d pole_sin / dt, d pole_cos / dt, d pole_speed / dt]

    Example
    -------
        equation([0.0, 0.0, 0.0, 1.0, 0.0], [0.0])
        # pole exactly upright, nothing moving, no push -> every rate is 0 (an unstable resting point)
    """
    cart_velocity = state[1]
    pole_sin_raw = state[2]
    pole_cos_raw = state[3]
    pole_speed = state[4]
    push = control[0]

    # Part A: make (sine, cosine) exactly length 1
    length = maths.sqrt(pole_sin_raw * pole_sin_raw + pole_cos_raw * pole_cos_raw)
    sin_angle = pole_sin_raw / length
    cos_angle = pole_cos_raw / length

    # Part B: the shared term (push, cart friction and the pull of the swinging pole)
    total_mass = cart_mass + pole_mass
    pole_pull = pole_mass * half_length * pole_speed * pole_speed * sin_angle
    common = (push - cart_friction * cart_velocity + pole_pull) / total_mass

    # Part C: how fast the pole's spin changes
    top_part = g * sin_angle - cos_angle * common - hinge_friction * pole_speed / (pole_mass * half_length)
    bottom_part = half_length * (4.0 / 3.0 - pole_mass * cos_angle * cos_angle / total_mass)
    pole_acceleration = top_part / bottom_part

    # Part D: how fast the cart's speed changes
    cart_acceleration = common - pole_mass * half_length * pole_acceleration * cos_angle / total_mass

    # Part E: the rates of change, one per state (same order as state_names)
    d_cart_position = cart_velocity
    d_cart_velocity = cart_acceleration
    d_pole_sin = cos_angle * pole_speed
    d_pole_cos = -sin_angle * pole_speed
    d_pole_speed = pole_acceleration

    return [d_cart_position, d_cart_velocity, d_pole_sin, d_pole_cos, d_pole_speed]
