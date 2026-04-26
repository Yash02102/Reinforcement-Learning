import numpy as np

from rl_lab import GridWorld, q_learning


def test_gridworld_reaches_goal_reward():
    env = GridWorld(rows=2, cols=2, goal=(1, 1))
    state, reward, done = env.step((1, 0), 1)

    assert state == (1, 1)
    assert reward == 1.0
    assert done is True


def test_q_learning_returns_q_values_for_all_states():
    env = GridWorld(rows=2, cols=2, goal=(1, 1))
    q_table = q_learning(env, episodes=5, seed=3)

    assert set(q_table) == set(env.states)
    assert all(values.shape == (env.num_actions,) for values in q_table.values())
    assert all(np.isfinite(values).all() for values in q_table.values())
