# Reinforcement Learning Lab

This repository is a learning-focused reinforcement learning lab. It contains small, readable implementations of classic RL ideas with deterministic tests and runnable experiments.

## What This Covers

- Multi-armed bandits and exploration strategies.
- Tabular grid-world environments.
- Q-learning as a baseline off-policy control algorithm.
- Simple experiment reporting without heavyweight training infrastructure.

## Repository Layout

- `src/rl_lab/` reusable RL environments and algorithms.
- `experiments/` runnable scripts for learning experiments.
- `docs/` compact notes for the concepts implemented here.
- `tests/` smoke tests for policies, environments, and updates.

## Quick Start

```bash
py -m pip install -e .[dev]
py -m pytest
py experiments/run_q_learning.py --episodes 200
```

The code is intentionally compact. It is meant for learning, debugging, and extension rather than benchmark-level performance.

## Learning Path

1. Start with `docs/bandits.md` to understand exploration versus exploitation.
2. Run the Q-learning experiment and inspect the final greedy policy.
3. Modify rewards or grid size in `src/rl_lab/gridworld.py`.
4. Add a new control algorithm under `src/rl_lab/` and compare it in `experiments/`.

## Public-Repo Notes

This repo is structured as a general learning lab. Generated caches, course-specific scaffolds, and submission-style files are intentionally excluded.
