from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GaussianBandit:
    """Stationary k-armed bandit with Gaussian rewards."""

    means: np.ndarray
    reward_std: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means, dtype=float)
        self.rng = np.random.default_rng(self.seed)

    @property
    def num_actions(self) -> int:
        return int(self.means.size)

    def step(self, action: int) -> float:
        return float(self.rng.normal(self.means[action], self.reward_std))

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.means))


@dataclass
class EpsilonGreedyBandit:
    """Incremental sample-average action-value learner."""

    num_actions: int
    epsilon: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.counts = np.zeros(self.num_actions, dtype=int)
        self.values = np.zeros(self.num_actions, dtype=float)

    def act(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))
        return int(np.argmax(self.values))

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        step_size = 1.0 / self.counts[action]
        self.values[action] += step_size * (reward - self.values[action])
