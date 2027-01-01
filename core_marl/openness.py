"""Learned openness: an agent copies more while its own value estimates are unsettled."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class OpennessConfig:
    """Defaults are those of the original full implementation (commit ca9e548, agents/ppo.py)."""
    start: float = 0.5
    low: float = 0.05
    high: float = 0.75
    rate: float = 0.01             # how far openness moves per meeting, in logits
    high_variance: float = 0.05    # above this variance openness rises, below it falls
    worst_critic_loss: float = 2.0  # no rise at all once the mediator's critic is this far off
    stuck_variance: float = 1e-4   # no reward and less variance than this: back to ``start``


class LearnedOpenness:
    """One agent's openness, adjusted once per meeting from what it just went through."""

    def __init__(self, config: OpennessConfig | None = None) -> None:
        self.config = config or OpennessConfig()
        self._logit = self._to_logit(self.config.start)

    @staticmethod
    def _to_logit(p: float) -> float:
        return math.log(p / (1 - p))

    @property
    def value(self) -> float:
        return 1 / (1 + math.exp(-self._logit))

    def update(self, values: Sequence[float], rewards: Sequence[float], critic_loss: float = 0.0) -> float:
        """``values`` are the agent's own value estimates for the steps it just took. Returns the new openness."""
        c = self.config
        variance = float(np.var(values))
        if sum(rewards) <= 0 and variance < c.stuck_variance:
            self._logit = self._to_logit(c.start)
        elif variance > c.high_variance:
            self._logit += c.rate * max(0.0, 1 - critic_loss / c.worst_critic_loss)
        else:
            self._logit -= c.rate
        self._logit = min(max(self._logit, self._to_logit(c.low)), self._to_logit(c.high))
        return self.value
