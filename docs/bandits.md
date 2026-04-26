# Bandits

Bandits isolate the exploration problem. The learner repeatedly chooses from a fixed set of actions, observes a reward, and updates action-value estimates.

The implementation in `src/rl_lab/bandits.py` uses:

- a stationary Gaussian reward model;
- epsilon-greedy action selection;
- incremental sample-average updates.

This is the smallest useful setting for seeing why exploration is necessary before moving to full Markov decision processes.
