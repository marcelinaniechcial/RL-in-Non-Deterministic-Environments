from gymnasium_env.envs import GridWorldEnv
from gymnasium_env.envs.grid_world import OBSTACLE_LOCATIONS
import numpy as np

def value_iteration(env: GridWorldEnv, discount: float, theta:float):
    # defining components of env
    """
        value_iteration is a function that estimates optimal policy by choisng best valued-action for each state

        :env GridWorldEnv: our custom gird-based environment
        :discount float: value used to calculating future rewards
        :theta float: accuracy of value estimations

        Returns: 
        :policy dict: dictionary with new best action for each state 
        :V dict : dictionary with estimated value for each state

    """ 
    # defining components of env
    states = [(tuple(map(int, state)), value) for state in env.states() for value in [True, False]]
    terminal = [(tuple(state), True) for state in env.terminal_states()]
    obstacles = [tuple(map(int, obstacle)) for obstacle in OBSTACLE_LOCATIONS]
    delta = 0
    policy = {}
    V = {} 

    for i in range(len(states)): # inital value for all states should be 0
        V[states[i]] = 0
        
    # main loop
    while True:
        delta = 0
        #iterating over all states
        for s in states:

            if s in terminal: #for terminal states we define "None" as action with probability 1
                policy[s] = [[1, None]]
                continue

            # delcaring variables best_action and best_value
            best_action = None
            best_value = float('-inf')
            
            # iterating over all possible actions
            for j in range(4):
                action = j
                new_place = np.clip(np.array(s[0]) + env._action_to_direction[action], 0, env.size - 1) #computing new state based on action j
                new_state = (tuple(new_place), np.array_equal(new_place, env._pick_up_location) or s[1]) #adding whether passanger was picked up to the new state value

                if tuple(map(int, new_place)) == s[0]: # checking if new move was invalid
                    continue

                reward = -0.5
                if np.array_equal(np.array(s[0]), env._pick_up_location) and not s[1]: # passanger is picked up
                    reward = 2
                if np.array_equal(np.array(s[0]), env._target_location) and not s[1]:  # passanger was NOT picked up and car is in target location
                    reward = -0.7
                if s[0] in obstacles: # If car hit a obstacle 
                    reward = -2
                
                # computing new value of state as reward + discount * value of new state
                value = reward + discount * V[new_state]
                if value >= best_value: #checking if current value (so current action) is best one possible
                    best_value =  value
                    best_action = action
            
            policy[s] = [[1.0, best_action]] # assigning probability to new best action in new policy
            delta = max(delta,abs(best_value-V[s])) #delta shows change in values of states
            V[s] = best_value #updating value
        
        if delta<theta: # controlling accuracy of approximation
            break

    return policy,V