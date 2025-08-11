import matplotlib.pyplot as plt
import seaborn as sns
import logging
import numpy as np

def visualization_values(V):
    # starting a grid 
    grid_no_passenger = np.zeros((6, 6))  
    grid_with_passenger = np.zeros((6, 6))  
    # iterating over values 
    for key,value in V.items():
        (x, y), has_pickup = key 
        if has_pickup==True:
            grid_with_passenger[y,x] = value 
        else:
            grid_no_passenger[y,x] = value
    
    #y labels are inversed compared to x labels
    y_labels = [str(5 - i) for i in range(6)]   

     #creating a figure with 2 plots

    fig,(ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    sns.heatmap(grid_no_passenger,annot=True,cmap="cividis",linewidths=.7, xticklabels=range(6),yticklabels=y_labels,ax=ax1)
    sns.heatmap(grid_with_passenger,annot=True,cmap="cividis",linewidths=.7, xticklabels=range(6),yticklabels=y_labels,ax=ax2)

    #addding labels, and title

    fig.suptitle('State Values', fontsize=18)
    ax1.set_title("Passenger hasn't been picked up")
    ax1.set_xlabel("X Coordinate")
    ax1.set_ylabel("Y Coordinate")
    ax2.set_title("Passenger has been picked up")
    ax2.set_xlabel("X Coordinate")

    plt.tight_layout()
    plt.show()


def visualization_policy(policy):
    grid_no_passenger = np.full((6, 6),"",dtype=object)  
    grid_with_passenger = np.full((6, 6),"",dtype=object)  
    numbers = np.zeros((6,6))
    directions = {0: "R", 1: "D", 2: "L", 3: "U"} 
    for key,value in policy.items():
        (x, y), has_pickup = key 
        # dictionary has structure of list(list(probability,direction))

        direction = value[0][1] 
        if has_pickup==True:
            grid_with_passenger[y,x] = directions.get(direction,"T") # T is terminal state - default value if no other direction
        else:
            grid_no_passenger[y,x] = directions.get(direction,"T")
    #creating a figure with 2 plots
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(15, 6))

    #y labels are inversed compared to x labels
    y_labels = [str(5 - i) for i in range(6)]   
    # directions are used as labels in the gird (annot=grid_(no/with)_passenger)
    sns.heatmap(numbers,annot=grid_no_passenger,fmt="",cmap="cividis",linewidths=.7, xticklabels=range(6),yticklabels=y_labels,cbar=False,ax=ax1)
    sns.heatmap(numbers,annot=grid_with_passenger,fmt="",cmap="cividis",linewidths=.7, xticklabels=range(6),yticklabels=y_labels,cbar=False,ax=ax2)
    #addding labels, and title
    fig.suptitle('Policy for car movement(U-up, D-down, L-left, R-right, T-terminal)', fontsize=18)

    ax1.set_title("Passenger hasn't been picked up")
    ax1.set_xlabel("X Coordinate")
    ax1.set_ylabel("Y Coordinate")
    ax2.set_title("Passenger has been picked up")
    ax2.set_xlabel("X Coordinate")


    plt.tight_layout()
    plt.show()

# Q-values part
Q_vals = np.load("./Monte_Carlo/Analysis/Q_values.npy")
adjusted_Q = np.max(Q_vals, axis=3)
adj_Q ={}

for row in range(adjusted_Q.shape[0]):
    print(row)
    for col in range(adjusted_Q.shape[1]):
        print(col)
        for isPicked in range(adjusted_Q.shape[2]):
            print(isPicked)
            adj_Q[(row,col),isPicked] = adjusted_Q[row,col,isPicked]

#isualization_values(adj_Q)

# Policy part
policy = np.load("./Monte_Carlo/Analysis/policy.npy")
adjusted_policy = np.argmax(policy, axis=3)
adj_policy ={}

for row in range(adjusted_policy.shape[0]):
    print(row)
    for col in range(adjusted_policy.shape[1]):
        print(col)
        for isPicked in range(adjusted_policy.shape[2]):
            print(isPicked)
            adj_policy[(row,col),isPicked] = [[0,adjusted_policy[row,col,isPicked]]]

visualization_policy(adj_policy)