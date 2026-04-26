from __future__ import annotations

import argparse

import numpy as np

from rl_lab import GridWorld, q_learning


ACTION_SYMBOLS = {0: "^", 1: ">", 2: "v", 3: "<"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small tabular Q-learning experiment.")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    env = GridWorld()
    q_table = q_learning(env, episodes=args.episodes, epsilon=args.epsilon, seed=args.seed)

    print("Greedy policy after Q-learning")
    for row in range(env.rows):
        symbols = []
        for col in range(env.cols):
            state = (row, col)
            if state == env.goal:
                symbols.append("G")
            else:
                symbols.append(ACTION_SYMBOLS[int(np.argmax(q_table[state]))])
        print(" ".join(symbols))


if __name__ == "__main__":
    main()
