import matplotlib.pyplot as plt
import seaborn as sns

from gymnasium_env.envs import GridWorldEnv
from .utils import *


def do_q_learning(env, is_stochastic, rewards):
    alpha = 0.1
    gamma = 0.85
    epsilon = 0.4
    min_epsilon = 0.01
    epsilon_decay = 0.995
    n_episodes = 15000
    max_steps = 200

    stability_threshold = 50
    stability_counter = 0
    last_policy = None
    episodes_until_stable = None

    # Initialising the environment
    env = env.unwrapped
    size = env.get_size()
    n_actions = env.get_action_space_size()
    n_states = size * size * 2  # size of the environment is 50 - 25 states for has_picked_up=False, and 25 for True

    train_environment = GridWorldEnv(size=6, is_stochastic=is_stochastic, reward_structure=rewards)

    # Intialising Q table
    q_table = np.zeros((n_states, n_actions))

    # Training
    for episode in range(n_episodes):

        observation, _ = train_environment.reset()
        has_pickup = False
        state = compute_index(observation, size, has_pickup)

        total_reward = 0

        for step in range(max_steps):

            action = choose_action(train_environment, q_table, state, epsilon)

            # Take the action and observe the result
            next_observation, reward, terminated, _, _ = train_environment.step(action)
            next_has_pickup = train_environment.has_reached_pickup_target
            next_state = compute_index(next_observation, size, next_has_pickup)

            # Q-learning update rule
            old_value = q_table[state, action]
            next_max = np.max(
                q_table[next_state, :])  # what is the best action given next state (whats the most rewarding action)

            q_table[state, action] = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)  #

            # Update state
            state = next_state
            has_pickup = next_has_pickup
            total_reward += reward

            if terminated:
                break

        # Epsilon decay
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        '''Finding optimal policy'''
        current_policy = get_current_policy(q_table)

        if last_policy is not None:
            if np.array_equal(current_policy, last_policy):
                stability_counter += 1
                if stability_counter >= stability_threshold and episodes_until_stable is None:
                    episodes_until_stable = episode - stability_threshold + 1
                    print(f"Policy stabilized after {episodes_until_stable} episodes")
            else:
                stability_counter = 0

        last_policy = current_policy.copy()

        if episode % 100 == 0:
            print(f"Episode: {episode}, Total Reward: {total_reward:.2f}, Epsilon: {epsilon:.4f}")

        # Break when optimal policy is found
        if stability_counter >= stability_threshold * 2:
            print(f"Early stopping at episode {episode} - policy has been stable for {stability_counter} episodes")
            break

    print(
        f"\nOptimal policy found after: {episodes_until_stable if episodes_until_stable is not None else 'N/A'} episodes")

    '''Visualisation'''
    q_values_before_pickup = q_table[:size * size].max(axis=1).reshape(size, size).T
    q_values_after_pickup = q_table[size * size:].max(axis=1).reshape(size, size).T

    cmap = plt.cm.get_cmap('viridis')
    plt.figure(figsize=(15, 5))

    # Before pickup
    plt.subplot(1, 2, 1)
    sns.heatmap(q_values_before_pickup, cmap='viridis', annot=True, fmt='.1f', cbar=True)
    plt.xlabel('Y Position')
    plt.ylabel('X Position')
    plt.title('Max Q-values (Before Pickup)')

    # After pickup
    plt.subplot(1, 2, 2)
    sns.heatmap(q_values_after_pickup, cmap='viridis', annot=True, fmt='.1f', cbar=True)
    plt.xlabel('Y Position')
    plt.ylabel('X Position')
    plt.title('Max Q-values (After Pickup)')

    plt.tight_layout()
    plt.show()

    # Testing
    env.reset()
    test_env = env

    for episode in range(1):
        observation, _ = test_env.reset()
        has_pickup = False
        state = compute_index(observation, size, has_pickup)
        total_reward = 0

        print("Episode", episode)

        for step in range(max_steps):
            test_env.render()
            action = np.argmax(q_table[state, :])
            next_observation, reward, terminated, _, _ = test_env.step(action)
            next_has_pickup = test_env.has_reached_pickup_target

            next_state = compute_index(next_observation, size, next_has_pickup)
            if step % 10 == 0 or next_has_pickup != has_pickup:
                status = "has pickup" if next_has_pickup else "no pickup"

            state = next_state
            has_pickup = next_has_pickup
            total_reward += reward

            if terminated:
                test_env.render()
                print("Finished with reward", reward)
                break
        if not terminated:
            print(f"Episode {episode} timed out with total reward {total_reward}")
