from __future__ import annotations

from dataclasses import dataclass


Action = int
State = tuple[int, int]


@dataclass(frozen=True)
class GridWorld:
    """Tiny deterministic grid world for tabular control experiments."""

    rows: int = 4
    cols: int = 4
    start: State = (0, 0)
    goal: State = (3, 3)
    step_reward: float = -0.01
    goal_reward: float = 1.0

    @property
    def num_actions(self) -> int:
        return 4

    @property
    def states(self) -> list[State]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def reset(self) -> State:
        return self.start

    def step(self, state: State, action: Action) -> tuple[State, float, bool]:
        if state == self.goal:
            return state, 0.0, True

        row, col = state
        if action == 0:
            row -= 1
        elif action == 1:
            col += 1
        elif action == 2:
            row += 1
        elif action == 3:
            col -= 1
        else:
            raise ValueError(f"Unknown action: {action}")

        next_state = (min(max(row, 0), self.rows - 1), min(max(col, 0), self.cols - 1))
        done = next_state == self.goal
        reward = self.goal_reward if done else self.step_reward
        return next_state, reward, done
