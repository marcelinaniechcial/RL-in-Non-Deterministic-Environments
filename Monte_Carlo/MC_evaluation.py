import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def create_heatmap(arr=np.random.rand(6,6,4), isPolicy=False):
    """Given an array representing the policy, creates the most likely moves in each state

    Args:
        arr (np.array, optional): An array representing the policy. Defaults to np.random.rand(6,6,4).
    
    Returns:
        None
    """
    if isPolicy:
        arr = np.argmax(arr, axis=2)
    
    df = pd.DataFrame(arr, index = [i for i in "ABCDEF"], columns = [i for i in "ABCDEF"])

    sns.heatmap(df,annot=True,fmt=".4f",cmap="cividis",linewidths=.7, xticklabels=range(6),yticklabels=range(6))

    plt.title('Policy evaluation', fontsize=16)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")

    plt.tight_layout()
    plt.show()
