"""Keeps one line per finished episode, so that a run can be scored afterwards."""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


def crafter_score(episodes: Iterable[Dict[str, Any]], achievements: Sequence[str]) -> float:
    """Crafter's own score, from 0 to 100: the geometric mean of how often each achievement is unlocked.

    ``exp(mean(log(1 + s))) - 1``, where ``s`` is the percentage of episodes that unlocked it.
    """
    unlocked = [set(e.get("achievements", ())) for e in episodes]
    if not unlocked:
        return 0.0
    rates = [100 * sum(a in u for u in unlocked) / len(unlocked) for a in achievements]
    return math.exp(sum(math.log(1 + r) for r in rates) / len(rates)) - 1


class EpisodeLog:
    """Appends ``{"step", "agent", "return", "length"}`` to a JSON lines file, plus any ``achievements``.

    When a run resumes from an earlier checkpoint, lines from after that step are dropped,
    because those episodes will be played again.
    """

    def __init__(self, path: str | Path, resume_step: int = 0, achievements: Sequence[str] = (), window: int = 100):
        self.path, self.achievements = Path(path), tuple(achievements)
        self._recent: deque = deque(maxlen=window)
        self._return: Dict[str, float] = {}
        self._length: Dict[str, int] = {}
        kept = [e for e in read_episodes(self.path) if e["step"] <= resume_step]
        self._recent.extend(kept)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps(e) + "\n" for e in kept))

    def add(self, step: int, rewards: Dict[str, float], done: Dict[str, bool], infos: Dict[str, Any]) -> None:
        finished = []
        for aid, reward in rewards.items():
            self._return[aid] = self._return.get(aid, 0.0) + reward
            self._length[aid] = self._length.get(aid, 0) + 1
            if done[aid]:
                row = {"step": step, "agent": aid, "return": round(self._return.pop(aid), 4), "length": self._length.pop(aid)}
                if self.achievements:
                    row["achievements"] = sorted(infos.get(aid, {}).get("achievements", ()))
                finished.append(row)
        if finished:
            self._recent.extend(finished)
            with self.path.open("a") as f:
                f.writelines(json.dumps(row) + "\n" for row in finished)

    def summary(self) -> Dict[str, float]:
        """Averages over the latest episodes of all agents together."""
        if not self._recent:
            return {}
        out = {f"episode_{k}": sum(e[k] for e in self._recent) / len(self._recent) for k in ("return", "length")}
        if self.achievements:
            out["crafter_score"] = crafter_score(self._recent, self.achievements)
        return out


def read_episodes(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
