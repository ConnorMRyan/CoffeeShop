"""A maze with a better exit that is hard to find and a worse one that is easy to find.

::

    ~~~~~~A~~~~~~    A: short exit, reward 1.0 (5 steps from the start in bridge4)
    ~~~~~~.~~~~~~    .: floor    ~: a drop (falling ends the episode, no reward)
    ~~~~~~.~~~~~~    #: wall (bumping into it does nothing)
    ~~~~~~.~~~~~~
    ~~~~~~.~~~~~~    The way to A is a bridge one cell wide over the drop, so a
    ######S######    wrong step falls off. The way to B is safe: a short passage
    ######.######    into a room whose whole bottom wall is the exit.
    ######.######
    #...........#    The variant sets the bridge's length. Random play finds B
    #...........#    about once in 5 episodes in every variant, and A about once
    #...........#    in 15 (bridge2), 56 (bridge3), 215 (bridge4) or 800 (bridge5).
    #...........#
    #BBBBBBBBBBB#    B: long exit, reward 0.4, at least 7 steps from the start
    #############

Each agent gets its own private copy, so agents only affect each other through
what they share. The agent sees exactly which cell it is in.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from envs.base import SocialEnvWrapper

MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # up, right, down, left
VARIANTS = ("bridge2", "bridge3", "bridge4", "bridge5")
SHORT_REWARD = 1.0
LONG_REWARD = 0.4
MAX_STEPS = 60


def build_map(bridge: int) -> list[str]:
    return (["~~~~~~A~~~~~~"] + ["~~~~~~.~~~~~~"] * bridge + ["######S######"] + ["######.######"] * 2
            + ["#...........#"] * 4 + ["#BBBBBBBBBBB#", "#############"])


class RareExitWrapper(SocialEnvWrapper):
    def __init__(self, variant: str = "bridge4", n_agents: int = 4, seed: int | None = None) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        super().__init__([f"agent_{i}" for i in range(n_agents)])
        self.variant = variant
        self.map = build_map(int(variant.removeprefix("bridge")))
        self.h, self.w = len(self.map), len(self.map[0])
        self.start = next((x, y) for y, row in enumerate(self.map) for x, c in enumerate(row) if c == "S")
        self.max_steps = MAX_STEPS
        self._pos: Dict[str, Tuple[int, int]] = {}
        self._t: Dict[str, int] = {}

    @property
    def obs_dim(self) -> int:
        return self.h * self.w

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)

    @property
    def act_space(self) -> gym.Space:
        return gym.spaces.Discrete(4)

    def cell_obs(self, x: int, y: int) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[y * self.w + x] = 1
        return obs

    def reset_agent(self, aid: str) -> np.ndarray:
        """Put one agent back at the start, leaving the others where they are."""
        self._t[aid] = 0
        self._pos[aid] = self.start
        return self.cell_obs(*self.start)

    def reset(self, seed: int | None = None):
        return {a: self.reset_agent(a) for a in self.agent_ids}, {a: {} for a in self.agent_ids}

    def step(self, actions: Dict[str, Any]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, action in actions.items():
            x, y = self._pos[aid]
            dx, dy = MOVES[int(action)]
            cell = self.map[y + dy][x + dx]
            if cell != "#":
                x, y = x + dx, y + dy
            self._t[aid] += 1
            exit_ = "short" if cell == "A" else "long" if cell == "B" else "fell" if cell == "~" else None
            done = exit_ is not None
            self._pos[aid] = (x, y)
            obs[aid] = self.cell_obs(x, y)
            rew[aid] = SHORT_REWARD if exit_ == "short" else LONG_REWARD if exit_ == "long" else 0.0
            term[aid] = done
            trunc[aid] = not done and self._t[aid] >= self.max_steps
            infos[aid] = {"exit": exit_ or ("timeout" if trunc[aid] else None)}
        return obs, rew, term, trunc, infos

    def get_global_obs(self) -> np.ndarray:
        return np.concatenate([self.cell_obs(*self._pos[a]) for a in self.agent_ids])

    def close(self) -> None:
        pass
