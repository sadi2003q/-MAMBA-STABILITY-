"""
Model predictive control, with optional offset-free correction.

----------------------------------------------------------------------------------------------------------
The idea in four lines
----------------------------------------------------------------------------------------------------------
At every control step (every time_step seconds):
    1. PLAN:    find N future control inputs that make the PREDICTED future look best (lowest cost)
    2. APPLY:   send only the FIRST planned input to the real system
    3. MEASURE: read the real system's new state
    4. REPEAT:  plan again from the new state (last plan, shifted by one step, is the starting guess)

----------------------------------------------------------------------------------------------------------
The cost of one plan (control.yaml, planner block)
----------------------------------------------------------------------------------------------------------
    cost =   sum over steps k = 1 .. N-1:   sum over states  state_weight       x (state_k - goal)^2
           + at the last step N:            sum over states  final_state_weight x (state_N - goal)^2
           + sum over steps k = 0 .. N-1:   sum over inputs  input_change_weight x (u_k - u_(k-1))^2
                                            (u_(-1) = the input applied at the last control step)

    Big state weights -> "get to the goal quickly".   Big input-change weight -> "do not jerk the input around".

----------------------------------------------------------------------------------------------------------
How the plan is found (the "solver")
----------------------------------------------------------------------------------------------------------
Gradient descent with Adam (the optimiser used for training), but here the numbers being changed are the N
planned INPUTS, not the model's weights. After each round every input is clipped back into its allowed range
(planner.input_limits). The best plan seen in any round is kept.

Many systems at once: the total cost is the SUM of each system's own cost, and each system's inputs only
appear in its own cost, so solving 100 plans together gives the same plans as solving them one by one, faster.

----------------------------------------------------------------------------------------------------------
Offset-free control (planner.offset_free: true)
----------------------------------------------------------------------------------------------------------
A learned model is never perfect. Near the goal its small error can make the controller stop a little short
of the goal, every time (a "steady-state offset"). The fix:
    every step, compare the predictor's one-step prediction from the last step with the measured state,
    keep a running average of the difference (the "correction"), and add it to every predicted step.
At rest, the correction becomes exactly the model's error there, so the corrected prediction is exactly right
at rest and the offset disappears.
"""

import torch


class PredictiveController:
    """
    Model predictive controller for S systems at once.

    Parameters
    ----------
    predictor : TrueEquationPredictor or TetherPredictor
    planner_settings : dict
        The planner block of control.yaml.
    goal_state : list of float
        The goal, one number per state (in state order).
    state_weights, final_state_weights : list of float
        One weight per state (in state order).
    input_change_weights : list of float
        One weight per input (in input order).
    input_limits : list of [low, high]
        One pair per input (in input order).
    device : torch.device
    quick : bool
        True = fewer solver rounds (code check only).

    Example
    -------
        controller = PredictiveController(predictor, planner, [0.0, 0.0], [50.0, 0.0], [100.0, 0.0],
                                          [0.5], [[-15.0, 15.0]], torch.device("cpu"))
        first_inputs = controller.solve(x_now, previous_inputs)
    """

    def __init__(self, predictor, planner_settings, goal_state, state_weights, final_state_weights,
                 input_change_weights, input_limits, device, quick=False):
        # Step 1: the predictor used to imagine the future
        self.predictor = predictor
        self.device = device

        # Step 2: cost settings (one number per state or per input)
        self.planning_horizon = int(planner_settings["planning_horizon"])
        self.goal_state = goal_state
        self.state_weights = state_weights
        self.final_state_weights = final_state_weights
        self.input_change_weights = input_change_weights
        self.input_limits = input_limits

        self.number_of_states = len(goal_state)
        self.number_of_inputs = len(input_change_weights)

        # Step 3: solver settings
        self.solver_rounds = int(planner_settings["solver_rounds"])
        self.solver_rounds_first_plan = int(planner_settings["solver_rounds_first_plan"])
        self.solver_step_size = float(planner_settings["solver_step_size"])
        if quick:
            self.solver_rounds = 10
            self.solver_rounds_first_plan = 10

        # Step 4: offset-free control settings
        self.offset_free = bool(planner_settings["offset_free"])
        self.offset_filter = float(planner_settings["offset_filter"])

        # Step 5: memory between control steps (emptied by reset())
        self.previous_plan = None     # last plan [S, N, number_of_inputs]
        self.correction = None        # offset-free correction [S, number_of_states]
        self.last_state = None        # the state at the previous control step [S, number_of_states]

    # ------------------------------------------------------------------------------------------------------
    def reset(self):
        """Forget the previous plan and the correction. Call this before starting a new run."""
        self.previous_plan = None
        self.correction = None
        self.last_state = None

    # ------------------------------------------------------------------------------------------------------
    def update_correction(self, x_now, previous_inputs):
        """
        Offset-free control: how wrong was the predictor's one-step prediction from the last step?

            last step the state was last_state and we applied previous_inputs.
            The predictor (WITHOUT correction) says we should now be at predicted_now.
            We really are at x_now.   mismatch = x_now - predicted_now
            correction = (1 - offset_filter) x old correction + offset_filter x mismatch

        Parameters
        ----------
        x_now : tensor [S, number_of_states]
        previous_inputs : tensor [S, number_of_inputs]
        """
        # Step 1: nothing to do if switched off, or at the first step of a run (nothing to compare yet)
        if not self.offset_free:
            return
        if self.last_state is None:
            return

        with torch.no_grad():
            # Step 2: the one-step prediction from the last step, without any correction
            one_input_plan = previous_inputs.unsqueeze(1)                     # [S, 1, number_of_inputs]
            one_step = self.predictor.predict(self.last_state, one_input_plan)
            predicted_now = one_step[:, 0, :]                                   # [S, number_of_states]

            # Step 3: how far off was it?
            mismatch = x_now - predicted_now

            # Step 4: update the running average
            if self.correction is None:
                self.correction = self.offset_filter * mismatch
            else:
                keep = 1.0 - self.offset_filter
                self.correction = keep * self.correction + self.offset_filter * mismatch

    # ------------------------------------------------------------------------------------------------------
    def cost(self, x_now, input_plan, previous_inputs):
        """
        The cost of each system's plan.

        Parameters
        ----------
        x_now : tensor [S, number_of_states]
        input_plan : tensor [S, N, number_of_inputs]
        previous_inputs : tensor [S, number_of_inputs]

        Returns
        -------
        tensor [S]   one cost per system (smaller is better)
        """
        # Step 1: imagine the future (with the correction, if offset-free control is on)
        predicted = self.predictor.predict(x_now, input_plan, self.correction)

        number_of_systems = x_now.shape[0]
        total = torch.zeros(number_of_systems, dtype=torch.float32, device=self.device)

        # Step 2: state part, one planned step at a time
        last_step = self.planning_horizon - 1
        for k in range(self.planning_horizon):
            # the last planned step uses the final-state weights
            if k == last_step:
                weights = self.final_state_weights
            else:
                weights = self.state_weights

            step_cost = None
            for i in range(self.number_of_states):
                error = predicted[:, k, i] - self.goal_state[i]
                term = weights[i] * error * error
                if step_cost is None:
                    step_cost = term
                else:
                    step_cost = step_cost + term

            total = total + step_cost

        # Step 3: input-change part: penalise jumps between consecutive inputs
        for j in range(self.number_of_inputs):
            input_before = previous_inputs[:, j]
            for k in range(self.planning_horizon):
                input_now = input_plan[:, k, j]
                change = input_now - input_before
                total = total + self.input_change_weights[j] * change * change
                input_before = input_now

        return total

    # ------------------------------------------------------------------------------------------------------
    def starting_guess(self, number_of_systems):
        """
        Warm start: last time's plan, moved one step forward in time.
            old plan:  [u0, u1, ..., u9]     (u0 has just been applied)
            new guess: [u1, u2, ..., u9, u9] (repeat the last input at the end)
        With no previous plan: all inputs at the middle of their limits.
        """
        if self.previous_plan is None:
            guess = torch.zeros(number_of_systems, self.planning_horizon, self.number_of_inputs,
                                dtype=torch.float32, device=self.device)
            for j in range(self.number_of_inputs):
                low = float(self.input_limits[j][0])
                high = float(self.input_limits[j][1])
                middle = (low + high) / 2.0
                guess[:, :, j] = middle
            return guess

        without_first = self.previous_plan[:, 1:, :]
        last_input = self.previous_plan[:, -1:, :]
        guess = torch.cat([without_first, last_input], dim=1)
        return guess.clone()

    def clip_to_limits(self, input_plan):
        """Clip every planned input back into its allowed range (in place)."""
        with torch.no_grad():
            for j in range(self.number_of_inputs):
                low = float(self.input_limits[j][0])
                high = float(self.input_limits[j][1])
                input_plan[:, :, j].clamp_(low, high)

    # ------------------------------------------------------------------------------------------------------
    def solve(self, x_now, previous_inputs):
        """
        Find the best plan for every system and return the FIRST planned input of each.

        Parameters
        ----------
        x_now : tensor [S, number_of_states]        current states (physical units)
        previous_inputs : tensor [S, number_of_inputs]   the input applied at the last control step

        Returns
        -------
        tensor [S, number_of_inputs]   the input to apply now
        """
        number_of_systems = x_now.shape[0]

        # Step 1: offset-free control: update the correction from what happened since the last step
        self.update_correction(x_now, previous_inputs)

        # Step 2: how many rounds? (the first plan has no warm start, so it gets more)
        if self.previous_plan is None:
            rounds = self.solver_rounds_first_plan
        else:
            rounds = self.solver_rounds

        # Step 3: the numbers the solver may change: the planned inputs
        input_plan = self.starting_guess(number_of_systems)
        input_plan.requires_grad_(True)
        optimiser = torch.optim.Adam([input_plan], lr=self.solver_step_size)

        # Step 4: remember the best plan found so far for each system
        best_plan = input_plan.detach().clone()
        best_cost = [float("inf")] * number_of_systems

        # Step 5: the improvement rounds
        for _ in range(rounds):
            optimiser.zero_grad()

            # 5a: cost of the current plans
            cost_each = self.cost(x_now, input_plan, previous_inputs)
            total_cost = cost_each.sum()

            # 5b: keep each system's best plan (before changing it)
            cost_list = cost_each.detach().tolist()
            for s in range(number_of_systems):
                if cost_list[s] < best_cost[s]:
                    best_cost[s] = cost_list[s]
                    best_plan[s] = input_plan.detach()[s]

            # 5c: gradient, one Adam step, then clip into the limits
            total_cost.backward()
            optimiser.step()
            self.clip_to_limits(input_plan)

        # Step 6: the plan after the last round has not been checked yet: check it too
        with torch.no_grad():
            cost_each = self.cost(x_now, input_plan, previous_inputs)
        cost_list = cost_each.tolist()
        for s in range(number_of_systems):
            if cost_list[s] < best_cost[s]:
                best_cost[s] = cost_list[s]
                best_plan[s] = input_plan.detach()[s]

        # Step 7: keep the best plan for the warm start next time, return its first input
        self.previous_plan = best_plan
        self.last_state = x_now.detach().clone()
        first_inputs = best_plan[:, 0, :].clone()
        return first_inputs
