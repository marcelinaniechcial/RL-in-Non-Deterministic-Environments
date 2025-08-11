import gymnasium
import gymnasium_env
from Monte_Carlo import MC_alg


def run_given_policy(env, policy, loc=[0,0]):
    isStochastic = len(policy.shape) == 4
    print(isStochastic)

    accumulated_reward = 0
    
    # env = gymnasium.make('gymnasium_env/GridWorld-v0', render_mode='human', size=6)
    env.reset(seed=42)
    isPicked = 0
    env = env.unwrapped
    
    location = loc
    if isStochastic:
        action = MC_alg.pick(policy[location[0], location[1], isPicked])
    else: 
        action = policy[location[0], location[1], isPicked]

    hasTerminated = False
    while not hasTerminated:
        observation, reward, hasTerminated, truncated, info = env.step(action)
        isPicked = 1 if env.has_reached_pickup_target else 0
    
        accumulated_reward += reward

        print('reward:', reward)
        #print('actions:', policy[location[0], location[1], isPicked])
        env.render()

        location = tuple(observation[gymnasium_env.envs.grid_world.ObservationKeys.AGENT])
        if isStochastic:
            action = MC_alg.pick(policy[location[0], location[1], isPicked])
        else: 
            action = policy[location[0], location[1], isPicked]
            

    print('reached end of episode')
    # env.close()
    return accumulated_reward