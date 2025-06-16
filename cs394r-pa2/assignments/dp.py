import gymnasium as gym
from typing import Tuple

import numpy as np
from interfaces.policy import Policy

from assignments.policy_deterministic_greedy import Policy_DeterministicGreedy

def value_prediction(
    env: gym.Env, 
    pi: Policy,
    initV: np.array,
    theta: float,
    gamma: float
) -> Tuple[np.array, np.array]:
    """
    Runs the value prediction algorithm to estimate the value function for a given policy.

    Sutton & Barto, p. 75, "Value Prediction"
    
    Parameters:
        env (gym.Env): environment with model information, i.e. you know transition dynamics and reward function
        pi (Policy): The policy to evaluate (behavior policy)
        initV (np.ndarray): Initial V(s); numpy array shape of [nS,]
        theta (float): The exit criteria
    Returns:
        tuple: A tuple containing:
            - V (np.ndarray): V_pi function; numpy array shape of [nS]
            - Q (np.ndarray): Q_pi function; numpy array shape of [nS,nA]
    """
    #####################
    # TODO: Implement Value Prediction Algorithm (Hint: Sutton Book p.75)
    # Hint: To get the action probability, use pi.action_prob(state,action)
    # Hint: Use the "env.P" to get the transition probabilities.
    #    env.P[state][action] returns a list of tuples [(prob, next_state, reward, done)]
    #    (Both our custom environments and OpenAI Gym environments have this attribute)
    #####################

    P = env.P
    nS = env.observation_space.n
    nA = env.action_space.n
    V = initV.copy()
    Q = np.zeros((nS, nA))

    while True:
        delta = 0
        for s in range(nS):
            v = V[s]
            new_v = 0
            for a in range(nA):
                pi_a = pi.action_prob(s, a)
                for prob, next_s, reward, done in P[s][a]:
                    new_v += pi_a * prob * (reward + gamma * V[next_s])
            V[s] = new_v
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break

        # Calculate Q after V converges
    for s in range(nS):
        for a in range(nA):
            Q[s][a] = sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, done in P[s][a])
    return V, Q

def value_iteration(env: gym.Env, initV: np.ndarray, theta: float, gamma: float) -> Tuple[np.array, Policy]:
    """
    Parameters:
        env (EnvWithModel): environment with model information, i.e. you know transition dynamics and reward function
        initV (np.ndarray): initial V(s); numpy array shape of [nS,]
        theta (float): exit criteria

    Returns:
        tuple: A tuple containing:
            - value (np.ndarray): optimal value function; shape of [nS]
            - policy (GreedyQPolicy): optimal deterministic policy
    """

    #####################
    # TODO: Implement Value Iteration Algorithm (Hint: Sutton Book p.83)
    # Hint: Use the "env.P" to get the transition probabilities.
    #    env.P[state][action] returns a list of tuples [(prob, next_state, reward, done)]
    #    (Both our custom environments and OpenAI Gym environments have this attribute)
    # Hint: Try updating the Q function in the `pi` policy object
    #####################
    nS = env.observation_space.n
    nA = env.action_space.n
    V = initV.copy()
    Q = np.zeros((nS, nA))
    P = env.P

    while True:
        delta = 0
        for s in range(nS):
            v = V[s]
            V[s] = max(
                sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, done in P[s][a])
                for a in range(nA)
            )
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break

    # Update Q after V converges
    for s in range(nS):
        for a in range(nA):
            Q[s][a] = sum(prob * (reward + gamma * V[next_s]) for prob, next_s, reward, done in P[s][a])

    # Create deterministic greedy policy
    return V, Policy_DeterministicGreedy(Q)
