"""A 6x6 grid with one hidden safe path. Any step off the path ends the episode.

Each agent has its own copy. The only reward is +1 at the exit, 15 correct moves
away, so random play succeeds about once in a billion episodes (4 ** 15).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from envs.base import SocialEnvWrapper

SIZE = 6
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # up, right, down, left
PATH_ACTIONS = (1, 1, 2, 2, 3, 2, 2, 1, 1, 1, 0, 0, 1, 2, 2)


def _walk() -> Tuple[Tuple[int, int], ...]:
    cells = [(0, 0)]
    for a in PATH_ACTIONS:
        cells.append((cells[-1][0] + MOVES[a][0], cells[-1][1] + MOVES[a][1]))
    return tuple(cells)


PATH = _walk()


def cell_obs(cell: Tuple[int, int]) -> np.ndarray:
    obs = np.zeros(SIZE * SIZE, dtype=np.float32)
    obs[cell[1] * SIZE + cell[0]] = 1
    return obs


class NeedleWrapper(SocialEnvWrapper):
    def __init__(self, n_agents: int = 4, render_mode: str | None = None) -> None:
        super().__init__([f"agent_{i}" for i in range(n_agents)])
        self._at: Dict[str, int] = {}

    @property
    def obs_dim(self) -> int:
        return SIZE * SIZE

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)

    @property
    def act_space(self) -> gym.Space:
        return gym.spaces.Discrete(4)

    def reset_agent(self, aid: str) -> np.ndarray:
        self._at[aid] = 0
        return cell_obs(PATH[0])

    def reset(self, seed: int | None = None):
        return {a: self.reset_agent(a) for a in self.agent_ids}, {a: {} for a in self.agent_ids}

    def expert_action(self, aid: str) -> int:
        return PATH_ACTIONS[self._at[aid]]

    def step(self, actions: Dict[str, Any]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, action in actions.items():
            safe = int(action) == PATH_ACTIONS[self._at[aid]]
            self._at[aid] += safe
            won = safe and self._at[aid] == len(PATH_ACTIONS)
            obs[aid] = cell_obs(PATH[self._at[aid]])
            rew[aid], term[aid], trunc[aid] = float(won), won or not safe, False
            infos[aid] = {"won": won}
        return obs, rew, term, trunc, infos

    def get_global_obs(self) -> np.ndarray:
        return np.concatenate([cell_obs(PATH[self._at[a]]) for a in self.agent_ids])

    def close(self) -> None:
        pass
