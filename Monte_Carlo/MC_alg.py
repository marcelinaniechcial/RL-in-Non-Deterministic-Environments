from gymnasium_env.envs import GridWorldEnv
import gymnasium_env
import numpy as np
import random
import run_given_policy

random.seed(42)


def random_argmax(arr):
    """Returns the index of the highest value in the array, if multiple values are highest
    returns one of them at random.

    Args:
        arr (np.array): Array of which the highest value index should be returned.

    Returns:
        highest_index (int): Index of highest value.
    """
    max_val = np.max(arr)
    arg_max = np.where(arr == max_val)[0]
    return np.random.choice(arg_max)


def pick(arr):
    """Given an array of probabilities, returns the index of one of them
    based on their values as probabilities. 

    Args:
        arr (np.array): Array that has probabilites as values.

    Returns:
        random_index (int): Index of an item in the array based on the values of the array as probabilities.
    """
    actions = [i for i in range(len(arr))]
    return np.random.choice(actions, p=arr)


def MC_ES(env, gamma, epsilon=0.1, size=(6, 6), poss_actions=4, n_runs=100):
    # Create an array for each state, action, and whether passenger was picked up a probability
    policy = np.ones((6, 6, 2, 4)) / poss_actions

    # Creates a grid for each index a zero value
    Q = np.zeros((list(size) + [2] + [poss_actions]))  # third dimension is whether passenger was picked up
    print("Q.shape():", Q.shape)

    # A dictionary returns is initiated, with an entry for each state-action pair
    returns = {((col, row), isPicked, a): [] for col in range(size[0]) for row in range(size[1])
               for isPicked in range(2) for a in range(poss_actions)
               }
    # print("returns:", returns)

    for episode in range(n_runs):
        isFinalEpisode = episode == n_runs - 1

        print("episode:", episode)
        # Create random starting action
        action = random.randint(0, poss_actions - 1)

        # Reset environment and place at starting position
        env = env.unwrapped
        env.set_location([0, 0])
        observation, _ = env.reset(seed=42)
        isPicked = 0
        s_start = tuple(observation[gymnasium_env.envs.grid_world.ObservationKeys.AGENT])

        # Generate an episode
        hasTerminated = False
        run = [(s_start, isPicked, action, 0)]  # reward is 0 in begin
        while not hasTerminated:
            observation, reward, hasTerminated, truncated, info = env.step(action)
            isPicked = 1 if env.has_reached_pickup_target else 0
            location = tuple(observation[gymnasium_env.envs.grid_world.ObservationKeys.AGENT])

            # Picks an action with probabilities defined in policy
            action = pick(policy[location[0], location[1], isPicked])
            run.append((location, isPicked, action, reward))

        G = 0
        # Keep track of all visited state action pairs
        visited = set()
        for i in range(len(run) - 1, -1, -1):
            s, isPicked, a, reward = run[i]
            # Score of state action pair
            G = gamma * G + reward

            # This algirthm only goes over first-visit states
            if (s, isPicked, a) not in visited:
                visited.add((s, isPicked, a))
                returns[s, isPicked, a].append(G)
                Q[s[0], s[1], isPicked, a] = np.mean(returns[s, isPicked, a])

                # Takes the 'highest' valued action using random_argmax
                highest_action = random_argmax(Q[s[0], s[1], isPicked])

                for action in range(poss_actions):
                    # If this is the best action, it gets the highest probability
                    if action == highest_action:
                        policy[s[0], s[1], isPicked, action] = 1 - epsilon + (epsilon / poss_actions)
                    # All other actions get a smaller probability
                    else:
                        policy[s[0], s[1], isPicked, action] = epsilon / poss_actions

        if isOptimal(policy):
            break

    return returns, policy, Q, episode


def isOptimal(stoch_policy):
    """"
    Checks whether policy is optimal, i.e. whether:
    (1) RIGHT, RIGHT, RIGHT, DOWN, RIGHT, DOWN, DOWN, LEFT, LEFT
    OR
    (2) RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, LEFT, LEFT

    Args:
        stoch_policy: A stochastic policy, as used in MC_ES

    Returns: 
        bool: True if policy is optimal, False otherwise
    """
    # Split policy in two deterministic policies for target picked and not picked
    det_policy = np.argmax(stoch_policy, axis=3)
    notPicked_policy = det_policy[:, :, 0]
    isPicked_policy = det_policy[:, :, 1]

    if notPicked1(notPicked_policy) == False and notPicked2(notPicked_policy) == False:
        return False

    for state, action in [
        ((4, 2), 1),  # D
        ((4, 3), 2),  # L
        ((3, 3), 2),  # L
    ]:

        if isPicked_policy[state] != action:
            return False

    return True


def notPicked1(notPicked_policy):
    """"
    Checks whether policy for not picked up targed is of form R, R, R, D, R, D
    """
    for state, action in [
        ((0, 0), 0),  # R 0
        ((1, 0), 0),  # R 0
        ((2, 0), 0),  # R 0
        ((3, 0), 1),  # D 1
        ((3, 1), 0),  # R 0
        ((4, 1), 1),  # D 1
    ]:

        if notPicked_policy[state] != action:
            return False
    return True


def notPicked2(notPicked_policy):
    """"
    Checks whether policy for not picked up targed is of form R, R, R, R, D, D
    """

    for state, action in [
        ((0, 0), 0),  # R 0
        ((1, 0), 0),  # R 0
        ((2, 0), 0),  # R 0
        ((3, 0), 0),  # R 0
        ((4, 0), 1),  # D 1
        ((4, 1), 1),  # D 1
    ]:
        if notPicked_policy[state] != action:
            return False
    return True
