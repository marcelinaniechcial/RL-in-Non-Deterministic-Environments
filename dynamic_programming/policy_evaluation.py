from gymnasium_env.envs import GridWorldEnv
from gymnasium_env.envs.grid_world import ObservationKeys
from gymnasium_env.envs.grid_world import OBSTACLE_LOCATIONS
import numpy as np

def policy_evaluation(policy: dict, env:GridWorldEnv, discount: float, theta: float):
    """
    policy_evaluation is a function that evaluates given policy by assigning value to each state 

    :policy dict: stochastic/determinsitc policy describing action of agent in each state
    :env GridWorldEnv: our custom gird-based environment
    :discount float: value used to calculating future rewards
    :theta float: accuracy of value estimations

    Returns: 
    :V dict : dictionary with estimated value for each state
    """ 
    
    # defining components of env
    states = [(tuple(map(int,state)),value) for state in env.states() for value in [True,False]] 
    terminal = [(tuple(state),True) for state in env.terminal_states()]
    obstacles = [tuple(map(int,obstacle)) for obstacle in OBSTACLE_LOCATIONS]
    V = {} 

    for i in range(len(states)): # inital value for all states should be 0
        V[states[i]] = 0

    #main loop
    while True:
        V_prev = V.copy() 
        delta = 0
        for s in states: 

            if s in terminal: #value of terminal state should not be changed
                continue
        
            new_value = 0 # value of current state
            current_policy = policy[tuple(s)] 

            for j in range(len(current_policy)): # looping over all possible actions 
                value = V[s]
                action = current_policy[j][1]
                reward = -0.5 # small negative reward for moving around

                if np.array_equal(np.array(s[0]), env._pick_up_location) and not s[1]:   # passanger is picked up  
                    reward = 2
                
                if  np.array_equal(np.array(s[0]), env._target_location) and not s[1]:  # passanger was NOT picked up and car is in target location
                    reward= -0.7

                if s[0] in obstacles: # If car hit a obstacle 
                    reward = -2

                new_place = np.clip(np.array(s[0]) + env._action_to_direction[action], 0, env.size - 1) #computing new state based on action
                new_state = (tuple(new_place), np.array_equal(new_place, env._pick_up_location) or s[1]) #adding whether passanger was picked up to the new state value
                
                # computing new value of state as sum over probabilities of action and values of new states
                new_value += current_policy[j][0]*(reward+discount*V_prev[new_state]) 

            V[s] = new_value
            delta = max(delta,abs(value-V[s])) #delta shows change in values of states
        
        V_prev = V.copy() #update of values of all states
       
        if delta<theta: # controlling accuracy of approximation
            break

    return V # returning dictionary[state]=value with  values for each state 