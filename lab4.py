import stat
import dataclasses
from agents import EntityAgent, UncertainAgent
from model import Location,GameState, GameAction, Wall, WizardMoves, Location, Crystal, Portal, Lava, GameTransitions, Observation, EmptyTile, LocationCounts, LocationDistribution
import random


class MDP:
    def __init__(self,initial_state: GameState, escape_reward:float,living_reward: float,death_reward:float, discount: float):
        self.game_state = initial_state
        self.living_reward = living_reward
        self.death_reward = death_reward
        self.escape_reward = escape_reward
        self.discount = discount



    def reward(self,source:GameState,target:GameState, action: GameAction) -> float:
        loc = target.active_entity_location
        if isinstance(target.tile_grid[loc.row][loc.col],Lava):
            return self.death_reward
        elif target.victory:
            return self.escape_reward
        else:
            return self.living_reward


    def transition_model(self,location: Location, action: GameAction) -> LocationDistribution:
        """
        Transition model of the MDP, gives conditional probability distribution of result location given starting location and action choice.
        """
        source_state = self.game_state.replace_active_entity_location(location)
        successors = GameTransitions.get_successors(source_state)
        actions = [a for a, _ in successors]
        successor_states = [state for _, state in successors]

        if action not in actions:
            return self.transition_model(location,WizardMoves.STAY)

        # Outcomes are either the desired outcome of the action, or a random other action each with 50% prob.
        possible_results = LocationCounts(self.game_state.grid_size)
        for i in range(len(actions)):
            if actions[i] == action:
                for _ in range(len(actions)+1):
                    possible_results.add_count(successor_states[i].active_entity_location)
            else:
                possible_results.add_count(successor_states[i].active_entity_location)

        return possible_results.normalize()

    def transition_distribution(self, source: LocationDistribution, action: GameAction) -> LocationDistribution:
        """
        Given a location distribution, calculate the new distribution that is a result of taking the given action.
        The easiest way to do this will involve sampling.
        """

        NUM_SAMPLES = 1000
        result_counts = LocationCounts(self.game_state.grid_size)

        for _ in range(NUM_SAMPLES):
            # Step 1: sample a location from the current belief distribution
            sampled_loc = source.sample()

            # Step 2: get the transition distribution FROM that specific location
            transition_dist = self.transition_model(sampled_loc, action)

            # Step 3: sample one result location from that transition
            result_loc = transition_dist.sample()

            # Step 4: count it
            result_counts.add_count(result_loc)

        # Step 5: normalize counts into a probability distribution
        return result_counts.normalize()


class LocationValues:
    def __init__(self, mdp: MDP):
        self.mdp = mdp
        self.value_grid = [[0.0 for _ in range(mdp.game_state.grid_size[1])] for _ in range(mdp.game_state.grid_size[0])]

    def value_iteration(self,k):
        for _ in range(k):
            self.value_iteration_update()

    def value_iteration_update(self):
        next_value_grid = [[0.0 for _ in range(self.mdp.game_state.grid_size[1])] for _ in range(self.mdp.game_state.grid_size[0])]
        rows, cols = self.mdp.game_state.grid_size

        for r in range(rows):
            for c in range(cols):
                loc = Location(r, c)
                state_at_loc = self.mdp.game_state.replace_active_entity_location(loc)
                successors = GameTransitions.get_successors(state_at_loc)

                if state_at_loc.victory or state_at_loc.defeat:
                    next_value_grid[r][c] = 0.0
                    continue

                if not successors:
                    next_value_grid[r][c] = 0.0
                    continue

                best_action_value = float('-inf')

                for action, result_state in successors:
                    transition_dist = self.mdp.transition_model(loc, action)
                    expected_value = 0.0
                    for next_loc in transition_dist.locations():
                        prob = transition_dist.probability(next_loc)
                        
                        matching_successors = [
                            s for a, s in GameTransitions.get_successors(state_at_loc)
                            if a == action and s.active_entity_location == next_loc
                        ]

                        if matching_successors:
                            next_state = matching_successors[0]
                        else:
                            next_state = self.mdp.game_state.replace_active_entity_location(next_loc)

                        r_val = self.mdp.reward(state_at_loc, next_state, action)


                        future_val = self.value_grid[next_loc.row][next_loc.col]
                        expected_value += prob * (r_val + self.mdp.discount * future_val)

                    if expected_value > best_action_value:
                        best_action_value = expected_value

                if best_action_value != float('-inf'):
                    next_value_grid[r][c] = best_action_value

        # These two lines must be OUTSIDE both for loops (no indentation)
        self.value_grid = next_value_grid
        return next_value_grid


        #TODO YOUR CODE HERE, CALCULATE NEXT VALUE AS A FUNCTION OF PREVIOUS VALUE
        raise NotImplementedError()

        return next_value_grid


class MDPAgent(UncertainAgent):
    values: LocationValues
    current_position_estimate: LocationDistribution
    current_score_estimate: int
    mdp: MDP

    def __init__(self, mdp: MDP, value_iteration_steps=100):
        self.mdp = mdp
        self.values = LocationValues(mdp)
        self.values.value_iteration(value_iteration_steps)
        self.current_position_estimate = LocationDistribution.from_game_state_uniform(mdp.game_state)

        # ADD THIS LINE:
        self.print_value_grid()
    
    # ADD THIS METHOD:
    def print_value_grid(self):
        print("\nValue Grid:")
        for r, row in enumerate(self.values.value_grid):
            for c, val in enumerate(row):
                tile = self.mdp.game_state.tile_grid[r][c]
                if isinstance(tile, Lava):
                    print(f"  LAVA ", end="")
                elif isinstance(tile, Portal):
                    print(f"  PORT ", end="")
                elif isinstance(tile, Wall):
                    print(f"  WALL ", end="")
                else:
                    print(f"{val:+6.1f} ", end="")
            print()

    def observation_likelihood(self, observation: Observation, loc: Location)-> float:
        portal_loc = self.mdp.game_state.get_all_tile_locations(Portal)[0]
        portal_dist = abs(loc.row-portal_loc.row) + abs(loc.col - portal_loc.col)

        if abs(portal_dist - observation.approximatePortalDist) > 1:
            return 0
        else:
            return 1.0/3.0

    def update_prior(self,action: GameAction):
        self.current_position_estimate = self.mdp.transition_distribution(self.current_position_estimate,action)


    def update_belief(self, observation: Observation):
        """
        Use Bayes rule to update your beliefs about the wizard location by updating self.current_position_estimate.
        You have prior belief of your current estimate P(Loc), and the observation likelihood model (P(Obs | Loc)).
        Use these to calculate the new belief.
        """

        #We need to update our belief for all possible locations. So lets start by creating a new distribution
        rows, cols = self.mdp.game_state.grid_size
        new_estimate = LocationDistribution([[0.0 for _ in range(cols)] for _ in range(rows)])

        #The new distribution should be set for each location
        for loc in self.current_position_estimate.locations():

            # P(Loc) — prior belief at this location
            prior = self.current_position_estimate.probability(loc)

            # P(Obs | Loc) — how likely is this observation if we're at loc?
            likelihood = self.observation_likelihood(observation, loc)

            # P(Loc | Obs) ∝ P(Obs | Loc) · P(Loc)
            new_estimate.update_probability(loc, likelihood * prior)

        new_estimate.renormalize()
        self.current_position_estimate = new_estimate

    def react(self, observation: Observation) -> GameAction:
        """
        Our uncertain agent only has noisy observations to guess where in the dungeon it is. Use the previously implemented parts to generate an estimate for the distribution of possible locations the wizard might be at, updating every turn with a new observation, and choose the action based off of your value iteration policy based on your estimate.
        """

        # Use Bayes Rule to update your beliefs about where you think the wizard is based off of the observation
        self.update_belief(observation)


        # Part 2: Choose the best action
        # use your calculated value iteration map of location values alongside your estimated location to choose the best action given your uncertain state.
        # There are multiple ways to do this, but some things to consider:
            # 1. You want to select the action which will have the highest expected value, given the probability distribution of the resultant states.
            # 2. The expected value of some quantity is just the weighted average value of that quantity in an outcome weighted by the probability of that outcome over all outcomes (and can be estimated by the average of a sufficiently big sample of outcomes sampled from the distribution)
            # 3. You can sample locations from any distribution, and can form distributions of locations from samples
            # 4. You can find the distribution of the results of an action for a given specific location
            # 5. You can calculate the reward of a specific transition as a result of a specific action with a specific result
            # 6. You have an estimate of the value of each result location
        NUM_SAMPLES = 500
        best_action = None
        best_value = float('-inf')

        for action in WizardMoves:
            total_value = 0.0

            for _ in range(NUM_SAMPLES):
                # Sample where we think we are
                sampled_loc = self.current_position_estimate.sample()

                # Apply action's transition from that location
                transition_dist = self.mdp.transition_model(sampled_loc, action)

                # Sample where we'd end up
                result_loc = transition_dist.sample()

                # Look up that location's value
                

                source_state = self.mdp.game_state.replace_active_entity_location(sampled_loc)

                matching_successors = [
                    s for a, s in GameTransitions.get_successors(source_state)
                    if a == action and s.active_entity_location == result_loc
                ]

                if matching_successors:
                    result_state = matching_successors[0]
                else:
                    result_state = self.mdp.game_state.replace_active_entity_location(result_loc)

                reward = self.mdp.reward(source_state, result_state, action)
                future_value = self.values.value_grid[result_loc.row][result_loc.col]

                total_value += reward + self.mdp.discount * future_value

            expected_value = total_value / NUM_SAMPLES

            if expected_value > best_value:
                best_value = expected_value
                best_action = action

        #When choosing an action, we must update our prior to account for the new distribution as a result of the action being taken
        self.update_prior(best_action)
        return best_action
