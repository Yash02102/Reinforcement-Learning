import numpy as np
from typing import override
from interfaces.policy import Policy

class Policy_DeterministicGreedy(Policy):
    def __init__(self, Q: np.ndarray[np.float64]):
        """
        Parameters:
        - Q (np.ndarray): Q function; numpy array shape of [nS,nA]
        """
        self.Q = Q

    @override
    def action(self, state: int) -> int:
        return int(np.argmax(self.Q[state]))

    @override
    def action_prob(self, state: int, action: int) -> float:
        best_action = self.action(state)
        return 1.0 if action == best_action else 0.0
