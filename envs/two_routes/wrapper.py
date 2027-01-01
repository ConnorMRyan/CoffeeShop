"""A small world with two equally good routes from start to goal.

Each agent gets its own private copy, so agents only affect each other through
what they share. The only reward is +1 for reaching the goal. Four variants:

- ``maze``:  a ring-shaped corridor. The agent sees exactly which cell it is in.
- ``fog``:   the same ring, but the agent sees only its row and the walls next
             to it, so cells along the top and bottom corridors look alike.
- ``steer``: the agent always moves forward and picks a sideways speed (one
             continuous number) to get round a block and back to a gate.
- ``trap``:  ``maze`` with a trap halfway up one side, which ends the episode. It
             is on the left for even-numbered agents and on the right for the rest,
             so the route that works for half the agents fails for the other half.
             Agents don't see the traps.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np

from envs.base import SocialEnvWrapper

MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))  # up, right, down, left
VARIANTS = ("maze", "fog", "steer", "trap")

# steer: sideways position x, forward step y
MAX_SIDE_SPEED = 0.2
BLOCK_HALF_WIDTH = 0.5
BLOCK_ROWS = range(6, 11)
GATE_HALF_WIDTH = 0.25
STEER_LENGTH = 16
WALL = 1.2


class TwoRoutesWrapper(SocialEnvWrapper):
    def __init__(self, variant: str = "maze", size: int = 9, n_agents: int = 4,
                 seed: int | None = None, render_mode: str | None = None) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if size < 5 or size % 2 == 0:
            raise ValueError("size must be an odd number of at least 5")
        super().__init__([f"agent_{i}" for i in range(n_agents)])
        self.variant, self.size = variant, size
        self.shortest = STEER_LENGTH if variant == "steer" else 2 * (size - 1)
        self.max_steps = STEER_LENGTH if variant == "steer" else 4 * self.shortest
        self._rng = np.random.default_rng(seed)
        # Which route is deadly for each agent: 0 (left), 1 (right) or None
        self.trapped_route = {a: i % 2 if variant == "trap" else None for i, a in enumerate(self.agent_ids)}
        self._pos: Dict[str, Tuple[float, int]] = {}
        self._t: Dict[str, int] = {}

    @property
    def obs_dim(self) -> int:
        return {"maze": self.size ** 2, "fog": self.size + 4, "steer": 2, "trap": self.size ** 2}[self.variant]

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(-2.0, 2.0, (self.obs_dim,), np.float32)

    @property
    def act_space(self) -> gym.Space:
        if self.variant == "steer":
            return gym.spaces.Box(-1.0, 1.0, (), np.float32)
        return gym.spaces.Discrete(4)

    def _open(self, x: int, y: int) -> bool:
        last = self.size - 1
        return 0 <= x <= last and 0 <= y <= last and (x in (0, last) or y in (0, last))

    def _obs(self, aid: str) -> np.ndarray:
        x, y = self._pos[aid]
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        if self.variant == "steer":
            obs[:] = x, 2 * y / STEER_LENGTH - 1
        elif self.variant in ("maze", "trap"):
            obs[y * self.size + x] = 1
        else:
            obs[y] = 1
            obs[self.size:] = [not self._open(x + dx, y + dy) for dx, dy in MOVES]
        return obs

    def reset_agent(self, aid: str) -> np.ndarray:
        """Put one agent back at the start, leaving the others where they are."""
        self._t[aid] = 0
        if self.variant == "steer":
            self._pos[aid] = (float(self._rng.uniform(-0.1, 0.1)), 0)
        else:
            self._pos[aid] = (self.size // 2, self.size - 1)
        return self._obs(aid)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return {a: self.reset_agent(a) for a in self.agent_ids}, {a: {} for a in self.agent_ids}

    def step(self, actions: Dict[str, Any]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, action in actions.items():
            x, y = self._pos[aid]
            self._t[aid] += 1
            if self.variant == "steer":
                x = float(np.clip(x + MAX_SIDE_SPEED * np.clip(action, -1, 1), -WALL, WALL))
                y += 1
                crashed = y in BLOCK_ROWS and abs(x) < BLOCK_HALF_WIDTH
                won = y == STEER_LENGTH and abs(x) < GATE_HALF_WIDTH
                done = crashed or y == STEER_LENGTH
            else:
                dx, dy = MOVES[int(action)]
                if self._open(x + dx, y + dy):
                    x, y = x + dx, y + dy
                route = self.trapped_route[aid]
                crashed = route is not None and (x, y) == (route * (self.size - 1), self.size // 2)
                won = (x, y) == (self.size // 2, 0)
                done = won or crashed
            self._pos[aid] = (x, y)
            obs[aid] = self._obs(aid)
            rew[aid] = float(won)
            term[aid] = done
            trunc[aid] = not done and self._t[aid] >= self.max_steps
            infos[aid] = {"won": won, "crashed": crashed, "x": x}
        return obs, rew, term, trunc, infos

    def expert_action(self, aid: str, route: int) -> float | int:
        """What a scripted demonstrator taking route 0 (left) or 1 (right) does here."""
        x, y = self._pos[aid]
        side = 1 if route else -1
        if self.variant == "steer":
            target = side * 0.75 if y < BLOCK_ROWS.stop - 1 else 0.0
            return float(np.clip((target - x) / MAX_SIDE_SPEED, -1, 1))
        edge = self.size - 1 if route else 0
        if y == 0:
            return 3 if route else 1
        if x == edge:
            return 0
        return 1 if route else 3

    def get_global_obs(self) -> np.ndarray:
        return np.concatenate([self._obs(a) for a in self.agent_ids])

    def close(self) -> None:
        pass


def demonstrate(env: TwoRoutesWrapper, route: int) -> List[Tuple[np.ndarray, float | int]]:
    """Run the scripted demonstrator once; return its (observation, action) steps."""
    aid = next(a for a in env.agent_ids if env.trapped_route[a] != route)
    obs, steps, done = env.reset_agent(aid), [], False
    while not done:
        act = env.expert_action(aid, route)
        steps.append((obs, act))
        nxt, _, term, trunc, info = env.step({aid: act})
        obs, done = nxt[aid], term[aid] or trunc[aid]
    if not info[aid]["won"]:
        raise RuntimeError("scripted demonstration failed")
    return steps
