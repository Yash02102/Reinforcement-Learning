from typing import Iterable, Tuple
import gymnasium as gym
import numpy as np

from interfaces.policy import RandomPolicy
from interfaces.solver import Solver, Hyperparameters

from assignments.policy_deterministic_greedy import Policy_DeterministicGreedy

def on_policy_n_step_td(
    trajs: Iterable[Iterable[Tuple[int,int,int,int]]],
    n: int,
    alpha: float,
    initV: np.array,
    gamma: float = 1.0
) -> Tuple[np.array]:
    """
    Runs the on-policy n-step TD algorithm to estimate the value function for a given policy.

    Sutton & Barto, p. 144, "n-step TD Prediction"

    Parameters:
        trajs (list): N trajectories generated using an unknown policy. Each trajectory is a 
            list in which each element is a tuple representing (s_t,a_t,r_{t+1},s_{t+1})
        n (int): The number of steps (the "n" in n-step TD)
        alpha (float): The learning rate
        initV (np.ndarray): initial V values; np array shape of [nS]
        gamma (float): The discount factor

    Returns:
        V (np.ndarray): $v_pi$ function; numpy array shape of [nS]
    """

    #####################
    # TODO: Implement On Policy n-Step TD algorithm
    # sampling (Hint: Sutton Book p. 144)
    #####################

    V = np.array(initV)
    for episode in trajs:
        # unpack episode into separate lists for easy indexing
        states  = [step[0] for step in episode]
        rewards = [step[2] for step in episode]  # r_{t+1}
        states.append(episode[-1][3])            # append final s_T for bootstrap

        T = len(rewards)               # number of real rewards in episode

        # iterate over each time-step t of the episode
        for t in range(T):
            # compute n-step return G_t^{(n)}
            G = 0.0
            # last index of real reward we will include
            upper = min(t + n, T)
            for k in range(t, upper):
                # reward at step k contributes γ^{k-t} * R_{k+1}
                G += (gamma ** (k - t)) * rewards[k]

            # add bootstrap term if episode not finished within n steps
            if t + n < T:
                G += (gamma ** n) * V[states[t + n]]

            # ordinary TD update
            s_t = states[t]
            V[s_t] += alpha * (G - V[s_t])

    return V


class NStepSARSAHyperparameters(Hyperparameters):
    """ Hyperparameters for NStepSARSA algorithm """
    def __init__(self, gamma: float, alpha: float, n: int):
        """
        Parameters:
            gamma (float): The discount factor
            alpha (float): The learning rate
            n (int): The number of steps (the "n" in n-step SARSA)
        """
        super().__init__(gamma)
        self.alpha = alpha
        """The learning rate"""
        self.n = n
        """The number of steps (the "n" in n-step SARSA)"""

class NStepSARSA(Solver):
    """
    Off-policy N-step SARSA using weighted importance sampling.
    """
    def __init__(self, env: gym.Env, hyperparameters):
        super().__init__("NStepSARSA", env, hyperparameters)
        self.Q = np.zeros((env.observation_space.n, env.action_space.n))
        self.pi = Policy_DeterministicGreedy(self.Q)

    def action(self, state):
        return self.pi.action(state)

    def train_episode(self):
        gama = self.hyperparameters.gamma
        alpha = self.hyperparameters.alpha
        n = self.hyperparameters.n
        env = self.env
        bpi = RandomPolicy(env.action_space.n)

        S, _ = env.reset()
        A = bpi.action(S)

        S_buf = [S]
        A_buf = [A]
        R_buf = [0.0]  # dummy reward for alignment

        T = float('inf')
        t = 0
        total_reward = 0.0

        while True:
            if t < T:
                prev_action = A_buf[-1]
                S_next, R, terminated, truncated, _ = env.step(prev_action)
                done = terminated or truncated
                total_reward += R

                S_buf.append(S_next)
                R_buf.append(R)

                if done:
                    T = t + 1
                else:
                    next_action = bpi.action(S_next)
                    A_buf.append(next_action)

            tau = t - n + 1
            if tau >= 0:
                # Calculate n-step return
                G = 0.0
                top = tau + n if T == float('inf') else min(tau + n, int(T))
                for i in range(tau + 1, top + 1):
                    G += (gama ** (i - tau - 1)) * R_buf[i]
                if tau + n < T:
                    s_boot = S_buf[tau + n]
                    a_boot = A_buf[tau + n]
                    G += (gama ** n) * self.Q[s_boot, a_boot]

                # Compute importance weight (errata-corrected)
                rho = 1.0
                rho_top = tau + n - 1 if T == float('inf') else top - 1
                for i in range(tau + 1, rho_top + 1):
                    s_i, a_i = S_buf[i], A_buf[i]
                    rho *= self.pi.action_prob(s_i, a_i) / bpi.action_prob(s_i, a_i)

                s_tau, a_tau = S_buf[tau], A_buf[tau]
                self.Q[s_tau, a_tau] += alpha * rho * (G - self.Q[s_tau, a_tau])
                self.pi.Q = self.Q  # update greedy policy

            if tau == T - 1:
                break

            t += 1

        return total_reward     