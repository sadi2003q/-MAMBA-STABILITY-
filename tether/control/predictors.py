"""
Predictors for model predictive control.

A predictor answers ONE question:
    "If the system is now at state x_now and I apply the control inputs u_0, u_1, ..., u_(N-1),
     where will it be after each step?"

Both predictors in this file have the same method, so the controller can use either one:

    predict(x_now, input_plan, correction=None)  ->  predicted states

        x_now        [S, number_of_states]           current state of S systems, physical units
        input_plan   [S, N, number_of_inputs]        N planned control inputs for each system, physical units
        correction   [S, number_of_states] or None   offset-free control only: a fixed correction (physical
                                                     units) added to the state after EVERY predicted step
        returns      [S, N, number_of_states]        predicted state after step 1, 2, ..., N

S = how many systems are controlled at the same time (100 starting points -> S = 100). They never affect each
other: row s of the answer depends only on row s of x_now and input_plan.

Everything uses PyTorch, so the controller can ask "if I change each planned input a tiny bit, how does the
cost change?" (the gradient). PyTorch works it out automatically.
"""

import torch

from tether.simulation_methods import one_small_step


# ==========================================================================================================
# 1. The perfect predictor: your own equation
# ==========================================================================================================
class TrueEquationPredictor:
    """
    Plans with the TRUE equation from equation.py (the same one that made the training data).

    A controller that uses this predictor is the best we can hope for: any gap between it and the Tether
    controller is caused by Tether's prediction mistakes.

    One step is simulated exactly like in the data (see simulate_one_step in make_data.py):
    the same simulation method (euler, midpoint, heun, runge_kutta_3 or runge_kutta_4; see
    simulation_methods.py), `substeps` small steps, lower limits after each small step.

    Parameters
    ----------
    equation : function
        equation(state, control) from equation.py. It is called with lists of PyTorch tensors here.
    time_step : float
    number_of_states, number_of_inputs : int
    simulation : dict or None
        From read_simulation_settings(). None = forward Euler, one step, no limits.

    Example
    -------
        predictor = TrueEquationPredictor(system.equation, 0.1, 2, 1)
        future = predictor.predict(torch.zeros(3, 2), torch.zeros(3, 10, 1))    # [3, 10, 2]
    """

    def __init__(self, equation, time_step, number_of_states, number_of_inputs, simulation=None):
        self.equation = equation
        self.time_step = float(time_step)
        self.number_of_states = int(number_of_states)
        self.number_of_inputs = int(number_of_inputs)

        if simulation is None:
            simulation = {"method": "euler", "substeps": 1, "lower_limits": [None] * self.number_of_states}
        self.simulation = simulation

    # ------------------------------------------------------------------------------------------------------
    def rates_as_one_tensor(self, state_tensor, control):
        """
        The rates of change from equation.py, as ONE tensor [number_of_states, S].

        The simulation methods (simulation_methods.py) need the state as one block they can add and scale,
        while equation.py wants a LIST with one tensor per state variable. This function translates:
            1. split the block into a list (row i = state variable i),
            2. call the equation,
            3. stack its answer back into a block.

        Parameters
        ----------
        state_tensor : tensor [number_of_states, S]
        control : list of tensors, one per input (each [S])

        Returns
        -------
        tensor [number_of_states, S]
        """
        # Step 1: one tensor per state variable
        state_list = []
        for i in range(self.number_of_states):
            state_list.append(state_tensor[i])

        # Step 2: the user's equation
        rates = self.equation(state_list, control)

        # Step 3: a plain number (for example a constant rate 0.0) becomes a tensor of the right size
        rate_rows = []
        for i in range(self.number_of_states):
            one_rate = rates[i]
            if not isinstance(one_rate, torch.Tensor):
                one_rate = torch.full_like(state_tensor[i], float(one_rate))
            rate_rows.append(one_rate)

        return torch.stack(rate_rows, dim=0)

    def apply_lower_limits(self, state):
        """Keep every state variable at or above its lower limit (lists of tensors)."""
        limited = []
        for i in range(self.number_of_states):
            limit = self.simulation["lower_limits"][i]
            if limit is None:
                limited.append(state[i])
            else:
                limited.append(torch.clamp(state[i], min=limit))
        return limited

    def one_step(self, current, control):
        """
        Move every system forward by ONE time step with the true equation.

        Parameters
        ----------
        current : list of tensors, one per state variable (each [S])
        control : list of tensors, one per input (each [S])

        Returns
        -------
        list of tensors, one per state variable
        """
        substeps = self.simulation["substeps"]
        small_step = self.time_step / substeps
        method = self.simulation["method"]

        # The rate of change for a given state block, with this step's control input held fixed
        def rate(state_tensor):
            return self.rates_as_one_tensor(state_tensor, control)

        for _ in range(substeps):
            # Step 1: the list of tensors -> one block [number_of_states, S]
            state_tensor = torch.stack(current, dim=0)

            # Step 2: one small step with the chosen method (simulation_methods.py)
            state_tensor = one_small_step(method, rate, state_tensor, small_step)

            # Step 3: back to a list, one tensor per state variable
            current = []
            for i in range(self.number_of_states):
                current.append(state_tensor[i])

            # Step 4: keep every state above its lower limit
            current = self.apply_lower_limits(current)

        return current

    # ------------------------------------------------------------------------------------------------------
    def predict(self, x_now, input_plan, correction=None):
        number_of_steps = input_plan.shape[1]

        # Step 1: split the current state into one tensor per state variable (each [S])
        current = []
        for i in range(self.number_of_states):
            current.append(x_now[:, i])

        predicted_states = []
        for k in range(number_of_steps):
            # Step 2: this step's control input, one tensor per input (each [S])
            control = []
            for j in range(self.number_of_inputs):
                control.append(input_plan[:, k, j])

            # Step 3: one true step for every state variable
            new_state = self.one_step(current, control)

            # Step 4: + the correction, if any (offset-free control)
            if correction is not None:
                corrected = []
                for i in range(self.number_of_states):
                    corrected.append(new_state[i] + correction[:, i])
                new_state = corrected

            # Step 5: the new state becomes the current state for the next step
            current = new_state

            # Step 6: store it as [S, number_of_states]
            predicted_states.append(torch.stack(current, dim=1))

        # Step 7: [S, N, number_of_states]
        return torch.stack(predicted_states, dim=1)


# ==========================================================================================================
# 2. The learned predictor: Tether
# ==========================================================================================================
class TetherPredictor:
    """
    Plans with the trained Tether model, in CHAINED mode: it gets the true current state once, then it is
    fed its own prediction for every next step (exactly what it was trained for).

    Tether works in NORMALISED units; the controller works in PHYSICAL units. So this class:
        1. converts the current state and the inputs to normalised units,
        2. runs Tether one step at a time,
        3. converts every prediction back to physical units.

    Parameters
    ----------
    model : TetherModel
        A trained model (from load_model).
    normaliser : Normaliser
        The normalisation numbers saved with the model.
    device : torch.device

    Example
    -------
        predictor = TetherPredictor(model, normaliser, torch.device("cpu"))
        future = predictor.predict(torch.zeros(3, 2), torch.zeros(3, 10, 1))    # [3, 10, 2]
    """

    def __init__(self, model, normaliser, device):
        # Step 1: the model, in evaluation mode, on the device
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        # Step 2: the model's weights stay fixed; only the planned inputs are changed by the controller
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        # Step 3: the normalisation numbers, as 32-bit tensors
        self.state_mean = torch.tensor(normaliser.state_mean, dtype=torch.float32, device=device)
        self.state_spread = torch.tensor(normaliser.state_spread, dtype=torch.float32, device=device)
        self.input_mean = torch.tensor(normaliser.input_mean, dtype=torch.float32, device=device)
        self.input_spread = torch.tensor(normaliser.input_spread, dtype=torch.float32, device=device)

        # Step 4: the same safety clamp as in training (normalised units)
        self.state_clamp = float(model.state_clamp)

    def predict(self, x_now, input_plan, correction=None):
        number_of_steps = input_plan.shape[1]

        # Step 1: current state in normalised units  [S, number_of_states]
        state = (x_now - self.state_mean) / self.state_spread

        # Step 2: offset-free control only: the correction in normalised units
        #   physical correction d  ->  normalised correction d / spread   (the mean cancels for a CHANGE)
        if correction is not None:
            correction_normalised = correction / self.state_spread

        predicted_states = []
        for k in range(number_of_steps):
            # Step 3: this step's input in normalised units  [S, number_of_inputs]
            control = input_plan[:, k, :]
            control_normalised = (control - self.input_mean) / self.input_spread

            # Step 4: Tether's predicted change of the state (the same calculation as in training)
            model_input = self.model.make_model_input(state, control_normalised)
            features = self.model.features(model_input)
            change = self.model.increment(features, model_input)

            # Step 5: next state = current state + change (+ correction), then the safety clamp
            state = state + change
            if correction is not None:
                state = state + correction_normalised
            state = torch.clamp(state, -self.state_clamp, self.state_clamp)

            # Step 6: store the prediction in physical units
            state_physical = state * self.state_spread + self.state_mean
            predicted_states.append(state_physical)

        # Step 7: [S, N, number_of_states]
        return torch.stack(predicted_states, dim=1)
