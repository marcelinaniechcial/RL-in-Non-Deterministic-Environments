import gymnasium
import Monte_Carlo.MC_alg
import Monte_Carlo.MC_evaluation
import Monte_Carlo
import logging
from run_given_policy import run_given_policy
import numpy as np

# Creates an environment
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def do_mc(env, isStochastic, rewards):
    # train_env = gymnasium.make('gymnasium_env/GridWorld-v0', render_mode='rgb_array', size=6, rewards=rewards)
    train_env = gymnasium.make('gymnasium_env/GridWorld-v0', render_mode='rgb_array', size=6, reward_structure=rewards)
    final_policy, fin_Q, fin_rew = Monte_Carlo.MC_alg.MC_ES(train_env, gamma=0.85,epsilon=0.4, n_runs=10_000)[1:]
    # env.close()

    # print("!!fin_rew:", fin_rew)
    # Saves Policy and Q-values in output directory
    #np.save("output/policy.npy", final_policy)
    #np.save("output/Q-values.npy", fin_Q)

    # If a yes-like answer is given, the final policy is carried out in a new window
    # human_policy_view = input("Do you want to see the policy in action?\n")
    # if 'y' in human_policy_view.lower():
        # Removes stochastic attribute
    run_policy = np.argmax(final_policy, axis=3)
    run_given_policy(env, run_policy)

# At the end returns a heatmap of the most probable move in each state
#Monte_Carlo.MC_evaluation.create_heatmap(arr=final_policy, isPolicy=True)