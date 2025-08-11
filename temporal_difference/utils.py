'''Stores all important functions used by both algorithms'''
import numpy as np

from gymnasium_env.envs.grid_world import ObservationKeys


def compute_index(obs, size, has_pickup):
    '''Transforms the 2D position into an index'''
    agent_pos = obs[ObservationKeys.AGENT]
    pos_index = agent_pos[0] * size + agent_pos[1]

    if has_pickup:
        return pos_index + (size * size)
    else:
        return pos_index


def choose_action(env, q_table, state, epsilon):
    '''Implements epsilon greeedy action selection'''
    if np.random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(q_table[state, :])


def get_current_policy(q_table):
    '''Get current policy from Q table'''
    return np.argmax(q_table, axis=1)
