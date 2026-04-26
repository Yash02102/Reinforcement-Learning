import numpy as np

from rl_lab import EpsilonGreedyBandit, GaussianBandit


def test_bandit_optimal_action_uses_highest_mean():
    env = GaussianBandit(np.array([0.0, 1.0, -1.0]))

    assert env.optimal_action == 1


def test_epsilon_greedy_update_tracks_reward_average():
    learner = EpsilonGreedyBandit(num_actions=2, epsilon=0.0)

    learner.update(1, 2.0)
    learner.update(1, 4.0)

    assert learner.values[1] == 3.0
