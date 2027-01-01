"""A 6x6 grid with one hidden safe path. Any step off the path ends the episode.

Each agent has its own copy. The only reward is +1 at the exit, 15 correct moves
away, so random play succeeds about once in a billion episodes (4 ** 15). Other
paths can be passed in; ``random_path`` draws one.

With ``on_mistake="back"``, a wrong step moves the agent one cell back along the path
instead, and the episode is cut off after ``max_steps``. Random play goes back three
times as often as forward, so it still almost never gets there.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import gymnasium as gym
import numpy as np

from envs.base import SocialEnvWrapper

SIZE = 6
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # up, right, down, left
PATH_ACTIONS = (1, 1, 2, 2, 3, 2, 2, 1, 1, 1, 0, 0, 1, 2, 2)


def walk(actions: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """The cells visited by ``actions``, starting from the top left corner."""
    cells = [(0, 0)]
    for a in actions:
        cells.append((cells[-1][0] + MOVES[a][0], cells[-1][1] + MOVES[a][1]))
    return tuple(cells)


PATH = walk(PATH_ACTIONS)


def cell_obs(cell: Tuple[int, int], size: int = SIZE) -> np.ndarray:
    obs = np.zeros(size * size, dtype=np.float32)
    obs[cell[1] * size + cell[0]] = 1
    return obs


def random_path(length: int, size: int, seed: int) -> Tuple[int, ...]:
    """Draw ``length`` moves that stay on the grid and never visit a cell twice."""
    if length >= size * size:
        raise ValueError(f"{length} moves don't fit on a {size}x{size} grid")
    rng = np.random.default_rng(seed)
    while True:
        cells, actions = [(0, 0)], []
        while len(actions) < length:
            x, y = cells[-1]
            free = [a for a, (dx, dy) in enumerate(MOVES)
                    if 0 <= x + dx < size and 0 <= y + dy < size and (x + dx, y + dy) not in cells]
            if not free:
                break  # boxed in: start again
            actions.append(int(rng.choice(free)))
            cells.append((x + MOVES[actions[-1]][0], y + MOVES[actions[-1]][1]))
        else:
            return tuple(actions)


class NeedleWrapper(SocialEnvWrapper):
    independent_episodes = True

    def __init__(self, n_agents: int = 4, render_mode: str | None = None,
                 path_actions: Sequence[int] = PATH_ACTIONS, size: int = SIZE,
                 on_mistake: str = "end", max_steps: int = 120) -> None:
        super().__init__([f"agent_{i}" for i in range(n_agents)])
        self.path_actions, self.size, self.path = tuple(path_actions), size, walk(path_actions)
        if len(set(self.path)) != len(self.path) or not all(0 <= v < size for cell in self.path for v in cell):
            raise ValueError("the path must stay on the grid and never visit a cell twice")
        if on_mistake not in ("end", "back"):
            raise ValueError(f"on_mistake must be 'end' or 'back', got {on_mistake!r}")
        self.on_mistake, self.max_steps = on_mistake, max_steps
        self._at: Dict[str, int] = {}
        self._t: Dict[str, int] = {}

    @property
    def obs_dim(self) -> int:
        return self.size ** 2

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)

    @property
    def act_space(self) -> gym.Space:
        return gym.spaces.Discrete(4)

    def reset_agent(self, aid: str) -> np.ndarray:
        self._at[aid] = self._t[aid] = 0
        return cell_obs(self.path[0], self.size)

    def reset(self, seed: int | None = None):
        return {a: self.reset_agent(a) for a in self.agent_ids}, {a: {} for a in self.agent_ids}

    def expert_action(self, aid: str) -> int:
        return self.path_actions[self._at[aid]]

    def step(self, actions: Dict[str, Any]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, action in actions.items():
            safe = int(action) == self.path_actions[self._at[aid]]
            back = self.on_mistake == "back"
            self._at[aid] = max(0, self._at[aid] + (1 if safe else -back))
            self._t[aid] += 1
            won = safe and self._at[aid] == len(self.path_actions)
            obs[aid] = cell_obs(self.path[self._at[aid]], self.size)
            rew[aid], term[aid] = float(won), won or not (safe or back)
            trunc[aid] = back and not won and self._t[aid] >= self.max_steps
            infos[aid] = {"won": won}
        return obs, rew, term, trunc, infos

    def get_global_obs(self) -> np.ndarray:
        return np.concatenate([cell_obs(self.path[self._at[a]], self.size) for a in self.agent_ids])

    def close(self) -> None:
        pass
