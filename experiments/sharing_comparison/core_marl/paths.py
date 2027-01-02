"""Share the whole way to a success, not only the step that was rewarded.

Follows the approach of PR 20: a step is worth copying by how much better
things went from there on than expected, and imitation takes its own
optimizer steps whose size is set by openness.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import torch


def worth_copying(rewards, values, dones, truncateds, last_value: float, gamma: float) -> np.ndarray:
    """max(0, discounted return - expected value) for every step of a rollout."""
    worth = np.zeros(len(rewards), dtype=np.float64)
    ret = last_value
    for t in reversed(range(len(rewards))):
        if truncateds[t]:
            ret = values[t]  # time limit: fall back on the estimate
        elif dones[t]:
            ret = 0.0
        ret = rewards[t] + gamma * ret
        worth[t] = max(0.0, ret - values[t])
    return worth


@dataclass
class Rollout:
    source: Any
    obs: torch.Tensor
    actions: torch.Tensor
    worth: np.ndarray
    times: np.ndarray


class PathBuffer:
    """Recent rollouts from every agent, sampled by worth with decay by age."""

    def __init__(self, per_agent: int = 10, gamma_time: float = 0.999, own_only: bool = False) -> None:
        self.own_only = own_only  # control: same updates, but nothing from others
        self.per_agent, self.gamma_time = per_agent, gamma_time
        self._rollouts: dict = {}

    def add(self, source, obs, actions, worth: np.ndarray, end_time: int) -> None:
        times = np.arange(end_time - len(worth) + 1, end_time + 1)
        self._rollouts.setdefault(source, deque(maxlen=self.per_agent)).append(
            Rollout(source, obs, actions, worth, times))

    def readable(self, reader) -> List[Rollout]:
        """Rollouts recorded by other agents (own ones if own_only)."""
        return [r for s, q in self._rollouts.items() if (s == reader) == self.own_only for r in q]

    def chances(self, rollouts: List[Rollout], now: int) -> np.ndarray:
        """How likely each step is to be copied, before scaling to a total of 1."""
        return np.concatenate([r.worth * self.gamma_time ** (now - r.times) for r in rollouts])

    def sample(self, reader, now: int, n: int, rng, weights: Optional[np.ndarray] = None
               ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """n of the readable steps, or None if nothing is worth copying. ``weights`` replaces the usual chances."""
        rollouts = self.readable(reader)
        if not rollouts:
            return None
        weights = self.chances(rollouts, now) if weights is None else weights
        if weights.sum() <= 0:
            return None
        picks = rng.choice(len(weights), size=n, p=weights / weights.sum())
        starts = np.cumsum([0] + [len(r.worth) for r in rollouts])
        which = np.searchsorted(starts, picks, side="right") - 1
        obs = torch.stack([rollouts[w].obs[p - starts[w]] for w, p in zip(which, picks)])
        actions = torch.stack([rollouts[w].actions[p - starts[w]] for w, p in zip(which, picks)])
        return obs, actions
