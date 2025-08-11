"Stores all important constants used by both algorithms"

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
