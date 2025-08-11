import gymnasium

from temporal_difference.q_learning import do_q_learning
from temporal_difference.sarsa import do_sarsa
from dynamic_programming.dynamic_programming import do_dynamic_programming
from MC_runner import do_mc
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

is_stochastic = False


class AlgorithmNames:
    DynamicProgramming = "DynamicProgramming"
    MonteCarlo = "MonteCarlo"
    TemporalDifference = "TemporalDifference"


algorithms = {
    AlgorithmNames.DynamicProgramming: [do_dynamic_programming],
    AlgorithmNames.TemporalDifference: [do_q_learning, do_sarsa],
    AlgorithmNames.MonteCarlo: [do_mc],
}

algorithm_rewards = {
    AlgorithmNames.TemporalDifference: [20, -10, 0, -1, -30],
    AlgorithmNames.DynamicProgramming: [20, -10, 0, -1, -30],
    AlgorithmNames.MonteCarlo: [300, -100, 0, 0, -30],
}


def get_rewards(algo_name):
    match algo_name:
        case AlgorithmNames.TemporalDifference:
            return algorithm_rewards[AlgorithmNames.TemporalDifference]
        case AlgorithmNames.DynamicProgramming:
            return algorithm_rewards[AlgorithmNames.DynamicProgramming]
        case AlgorithmNames.MonteCarlo:
            return algorithm_rewards[AlgorithmNames.MonteCarlo]


env = None
for algorithm_name, algorithms in algorithms.items():
    rewards = get_rewards(algorithm_name)

    for algorithm in algorithms:
        env = gymnasium.make(
            "gymnasium_env/GridWorld-v0",
            render_mode="human",
            size=6,
            is_stochastic=is_stochastic,
            reward_structure=rewards
        )
        env.reset(seed=42)

        algorithm(env, is_stochastic, rewards)

env.close()
