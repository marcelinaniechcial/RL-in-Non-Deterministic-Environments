from gymnasium_env.envs import GridWorldEnv
from gymnasium_env.envs.grid_world import OBSTACLE_LOCATIONS
from dynamic_programming.policy_evaluation import policy_evaluation
import numpy as np

def policy_improvement(V: dict, old_policy: dict, env: GridWorldEnv, discount: float):
    """
    policy_improvenment is a function that improves given policy by choosing action with best value at each state
    The function is build for stochastic environments although it converges to best-deterministic policy
     
    :V dic: values approximation for each state
    :old_policy dict: stochastic/determinsitc policy describing action of agent in each state
    :env GridWorldEnv: our custom gird-based environment
    :discount float: value used to calculating future rewards

    Returns: 
    :new_policy dict : dictionary with new best action for each state 
    """ 

    # defining components of env
    states = [(tuple(map(int, state)), value) for state in env.states() for value in [True, False]]
    terminal = [(tuple(state), True) for state in env.terminal_states()]
    obstacles = [tuple(map(int, obstacle)) for obstacle in OBSTACLE_LOCATIONS]
    new_policy = {}
   
    
    while True:
        policy_stable = True
        for s in states:
            # acessing old action, if there is no such action we get [[1,None]] which is sign of terminal state
            old_action = old_policy.get(s, [[1, None]])[0][1]

            if s in terminal:  #for terminal states we define "None" as action with probability 1
                new_policy[s] = [[1, None]]
                continue

            # delcaring variables best_action and best_value
            best_action = None
            best_value = float('-inf')
            
            # iterating over all possible actions
            for j in range(4):
                action = j
                new_place = np.clip(np.array(s[0]) + env._action_to_direction[action], 0, env.size - 1)  #computing new state based on action j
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
                if value >= best_value:  #checking if current value (so current action) is best one possible
                    best_value = value
                    best_action = action
            
            new_policy[s] = [[1.0, best_action]] # assigning probability to new best action in new policy
            if old_action != best_action: #checking whether any actions were changed 
                policy_stable = False

        if policy_stable: # loop continues until there is no action changed in iteration
            break

        V = policy_evaluation(new_policy,env,discount,0.01) # evaluating new policy
        old_policy=new_policy

    return new_policy