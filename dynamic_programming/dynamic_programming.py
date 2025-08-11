import matplotlib.pyplot as plt
import seaborn as sns
import logging
import numpy as np

from dynamic_programming.value_iteration import value_iteration


def visualization_values(V):
    # starting a grid 
    grid_no_passenger = np.zeros((6, 6))
    grid_with_passenger = np.zeros((6, 6))
    # iterating over values 
    for key, value in V.items():
        (x, y), has_pickup = key
        if has_pickup == True:
            grid_with_passenger[y, x] = value
        else:
            grid_no_passenger[y, x] = value

    # y labels are inversed compared to x labels
    y_labels = [str(5 - i) for i in range(6)]

    # creating a figure with 2 plots

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    sns.heatmap(grid_no_passenger, annot=True, cmap="cividis", linewidths=.7, xticklabels=range(6),
                yticklabels=y_labels, ax=ax1)
    sns.heatmap(grid_with_passenger, annot=True, cmap="cividis", linewidths=.7, xticklabels=range(6),
                yticklabels=y_labels, ax=ax2)

    # addding labels, and title

    fig.suptitle('Policy evaluation', fontsize=18)
    ax1.set_title("Passenger hasn't been picked up")
    ax1.set_xlabel("X Coordinate")
    ax1.set_ylabel("Y Coordinate")
    ax2.set_title("Passenger has been picked up")
    ax2.set_xlabel("X Coordinate")

    plt.tight_layout()
    plt.show()


def visualization_policy(policy):
    grid_no_passenger = np.full((6, 6), "", dtype=object)
    grid_with_passenger = np.full((6, 6), "", dtype=object)
    numbers = np.zeros((6, 6))
    directions = {0: "R", 1: "D", 2: "L", 3: "U"}
    for key, value in policy.items():
        (x, y), has_pickup = key
        # dictionary has structure of list(list(probability,direction))

        direction = value[0][1]
        if has_pickup == True:
            grid_with_passenger[y, x] = directions.get(direction,
                                                       "T")  # T is terminal state - default value if no other direction
        else:
            grid_no_passenger[y, x] = directions.get(direction, "T")
    # creating a figure with 2 plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # y labels are inversed compared to x labels
    y_labels = [str(5 - i) for i in range(6)]
    # directions are used as labels in the gird (annot=grid_(no/with)_passenger)
    sns.heatmap(numbers, annot=grid_no_passenger, fmt="", cmap="cividis", linewidths=.7, xticklabels=range(6),
                yticklabels=y_labels, cbar=False, ax=ax1)
    sns.heatmap(numbers, annot=grid_with_passenger, fmt="", cmap="cividis", linewidths=.7, xticklabels=range(6),
                yticklabels=y_labels, cbar=False, ax=ax2)
    # addding labels, and title
    fig.suptitle('Policy for car movement(U-up, D-down, L-left, R-right, T-terminal)', fontsize=18)
    ax1.set_title("Passenger hasn't been picked up")
    ax1.set_xlabel("X Coordinate")
    ax1.set_ylabel("Y Coordinate")
    ax2.set_title("Passenger has been picked up")
    ax2.set_xlabel("X Coordinate")

    plt.tight_layout()
    plt.show()


logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

has_terminated = False


def do_dynamic_programming(env, is_stochastic, rewards):
    policy = {}
    env = env.unwrapped

    for state in env.states():
        # equal probability to go each way policy as initial policy
        policy[(tuple(state), False)] = [[0.25, 0], [0.25, 1], [0.25, 2], [0.25, 3]]
        policy[(tuple(state), True)] = [[0.25, 0], [0.25, 1], [0.25, 2], [0.25, 3]]

    # run value iteration evaluation and visualisation
    policy, value = value_iteration(env, 0.9, 0.01)
    visualization_values(value)
    visualization_policy(policy)
