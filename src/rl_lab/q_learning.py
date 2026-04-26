from __future__ import annotations

import numpy as np

from .gridworld import GridWorld, State


def _epsilon_greedy(q_values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(q_values.size))
    return int(np.argmax(q_values))


def q_learning(
    env: GridWorld,
    episodes: int,
    alpha: float = 0.2,
    gamma: float = 0.95,
    epsilon: float = 0.1,
    max_steps: int = 100,
    seed: int = 0,
) -> dict[State, np.ndarray]:
    """Train a tabular Q-learning agent on a deterministic GridWorld."""

    rng = np.random.default_rng(seed)
    q_table = {state: np.zeros(env.num_actions, dtype=float) for state in env.states}

    for _ in range(episodes):
        state = env.reset()
        for _ in range(max_steps):
            action = _epsilon_greedy(q_table[state], epsilon, rng)
            next_state, reward, done = env.step(state, action)
            bootstrap = 0.0 if done else float(np.max(q_table[next_state]))
            target = reward + gamma * bootstrap
            q_table[state][action] += alpha * (target - q_table[state][action])
            state = next_state
            if done:
                break

    return q_table
