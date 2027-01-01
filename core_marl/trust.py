"""Earned trust: believe an agent's reported rewards only if copying it pays off."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np


@dataclass
class Lesson:
    teacher: str
    start: float  # the learner's average when the lesson began
    age: int = 0


class EarnedTrust:
    """Gives each agent one teacher at a time, and judges teachers by results.

    An agent only copies someone who reports doing better than it does. If it gets at
    least halfway from where it started to what the teacher reports, the teacher gains
    trust. If it gets worse, or ``patience`` meetings pass without that, the teacher
    loses trust and the agent draws a new one, favouring trusted agents. Running out
    of patience costs a well-trusted teacher little: others managed, so this learner
    may just be slow. Trust is shared, so everyone learns from one agent's experience.
    """

    def __init__(self, patience: int = 24, rate: float = 0.5, floor: float = 0.05) -> None:
        self.patience, self.rate, self.floor = patience, rate, floor
        self.trust: Dict[str, float] = {}
        self._lessons: Dict[str, Lesson] = {}
        self._lowest: Dict[str, float] = {}

    def _trust(self, aid: str) -> float:
        return self.trust.get(aid, 0.5)

    def _judge(self, teacher: str, good: bool, weight: float = 1.0) -> None:
        moved = self._trust(teacher) + self.rate * weight * (float(good) - self._trust(teacher))
        self.trust[teacher] = max(self.floor, moved)

    def teacher(self, aid: str, averages: Dict[str, float]) -> str | None:
        """Who this agent should copy now, or None. Call once per agent per meeting.

        ``averages`` is every agent's average episode reward, as reported.
        """
        if aid not in averages:
            return None
        me = averages[aid]
        self._lowest[aid] = min(me, self._lowest.get(aid, me))
        better = [a for a, v in averages.items() if a != aid and v > me + 0.05 * abs(v)]

        lesson = self._lessons.get(aid)
        if lesson is not None:
            lesson.age += 1
            goal = averages.get(lesson.teacher, lesson.start)
            got_worse = lesson.start - me > 0.3 * (lesson.start - self._lowest[aid]) > 0
            if me >= lesson.start + 0.5 * (goal - lesson.start) and not got_worse:
                self._judge(lesson.teacher, good=True)
            elif got_worse or lesson.age >= self.patience:
                self._judge(lesson.teacher, good=False, weight=1.0 if got_worse else 1 - self._trust(lesson.teacher))
                lesson = None
            # Don't finish a lesson with someone when a far more trusted teacher is around
            if lesson and max(map(self._trust, better), default=0) >= 1.5 * self._trust(lesson.teacher):
                lesson = None
            if lesson and lesson.teacher not in better:
                lesson = None
        if lesson is None and better:
            weights = np.array([self._trust(a) ** 2 for a in better])
            lesson = Lesson(better[np.random.choice(len(better), p=weights / weights.sum())], start=me)
        if lesson is None:
            self._lessons.pop(aid, None)
            return None
        self._lessons[aid] = lesson
        return lesson.teacher

    def state_dict(self) -> Dict[str, Any]:
        return {"trust": dict(self.trust), "lowest": dict(self._lowest),
                "lessons": {a: (x.teacher, x.start, x.age) for a, x in self._lessons.items()}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.trust, self._lowest = dict(state["trust"]), dict(state["lowest"])
        self._lessons = {a: Lesson(*x) for a, x in state["lessons"].items()}
