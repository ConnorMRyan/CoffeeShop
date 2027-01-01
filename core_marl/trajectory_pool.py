from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """One whole episode, and the strategy its author was following."""
    strategy: int
    steps: List[Tuple[np.ndarray, Any]]  # (observation, action)
    ret: float


class TrajectoryPool:
    """Shared pool of whole episodes, grouped by strategy.

    Keeps the best ``capacity`` episodes for each strategy: highest return
    first, then shortest. On a tie the episode that was there first stays, so a
    strategy cannot be crowded out by copies of another one.
    """

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self._groups: Dict[int, List[Trajectory]] = {}

    def add(self, traj: Trajectory) -> None:
        group = self._groups.setdefault(traj.strategy, [])
        group.append(traj)
        group.sort(key=lambda t: (-t.ret, len(t.steps)))  # stable sort
        del group[self.capacity:]

    def sample(self, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` steps, each from a random episode of a random strategy."""
        if not self._groups:
            raise ValueError("the pool is empty")
        keys = sorted(self._groups)
        obs, acts, tags = [], [], []
        for _ in range(n):
            group = self._groups[keys[rng.integers(len(keys))]]
            traj = group[rng.integers(len(group))]
            o, a = traj.steps[rng.integers(len(traj.steps))]
            obs.append(o)
            acts.append(a)
            tags.append(traj.strategy)
        return np.stack(obs), np.asarray(acts), np.asarray(tags)

    def __len__(self) -> int:
        return sum(len(g) for g in self._groups.values())
