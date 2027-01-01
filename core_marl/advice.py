"""Picking advice: each agent checks shared steps against what happened to it."""
from __future__ import annotations

from collections import deque
from hashlib import blake2b
from typing import Any, Callable, Deque, Dict, Set

import numpy as np

from core_marl.experience_buffer import ExperienceBatch

GRAIN = 0.1  # observations (and continuous actions) closer than about this count as the same


def step_key(obs: Any, act: Any) -> bytes:
    """A short fingerprint of "this move in this situation"."""
    parts = np.append(np.asarray(obs, dtype=np.float32).ravel(), np.float32(act))
    # Adding zero turns -0.0 into 0.0, which would otherwise count as different
    return blake2b((np.round(parts / GRAIN) + 0.0).tobytes(), digest_size=8).digest()


class AdvicePicker:
    """Re-weighs shared steps for each agent, using only that agent's own episodes.

    - A move that ever ended one of its episodes with nothing to show for it is
      never copied again.
    - A move from its latest episode that beat its own average is ``boost`` times as
      likely to be copied.

    This assumes that what ended an episode once always will, and that endings worth
    reaching pay a positive reward. Running out of time is not held against a move.
    Where an exact situation hardly ever comes back, as with camera images, nothing
    matches and sharing is left as it was.
    """

    def __init__(self, boost: float = 4.0, window: int = 100) -> None:
        self.boost, self.window = boost, window
        self._deadly: Dict[str, Set[bytes]] = {}
        self._worked: Dict[str, Set[bytes]] = {}
        self._tried: Dict[str, Set[bytes]] = {}
        self._earned: Dict[str, float] = {}
        self._recent: Dict[str, Deque[float]] = {}

    def watch(self, batch: ExperienceBatch) -> None:
        """Learn from what happened to each agent. Call once per meeting, with its own steps."""
        for t, row in enumerate(batch.observations):
            for aid, obs in row.items():
                key = step_key(obs, batch.actions[t][aid])
                info = batch.infos[t].get(aid, {}) if batch.infos else {}
                reward = info.get("raw_reward", batch.rewards[t][aid])
                terminated = batch.terminated[t].get(aid, False)
                truncated = batch.truncated[t].get(aid, False)
                tried = self._tried.setdefault(aid, set())
                tried.add(key)
                self._earned[aid] = self._earned.get(aid, 0.0) + reward
                if terminated and not truncated and reward <= 0:
                    self._deadly.setdefault(aid, set()).add(key)
                if terminated or truncated:
                    self._finish(aid)

    def _finish(self, aid: str) -> None:
        recent = self._recent.setdefault(aid, deque(maxlen=self.window))
        total = self._earned.pop(aid)
        tried = self._tried.pop(aid)
        if recent and total > sum(recent) / len(recent):
            self._worked[aid] = tried
        recent.append(total)

    def weigher(self, aid: str) -> Callable[[bytes], float]:
        """What to multiply a shared step's chance of being copied by, for this agent."""
        deadly, worked = self._deadly.get(aid, set()), self._worked.get(aid, set())
        return lambda key: 0.0 if key in deadly else self.boost if key in worked else 1.0

    def state_dict(self) -> Dict[str, Any]:
        return {"deadly": {a: set(s) for a, s in self._deadly.items()},
                "worked": {a: set(s) for a, s in self._worked.items()},
                "recent": {a: list(d) for a, d in self._recent.items()}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Episodes under way are not saved, because training restarts them."""
        self._deadly = {a: set(s) for a, s in state["deadly"].items()}
        self._worked = {a: set(s) for a, s in state["worked"].items()}
        self._recent = {a: deque(d, maxlen=self.window) for a, d in state["recent"].items()}
        self._tried, self._earned = {}, {}
