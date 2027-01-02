"""A gate on copying: copy a peer only at what it is measurably better at, and only while that pays off."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

RETURN = "return"  # the one skill there is when the environment reports none


@dataclass
class GateConfig:
    window: int = 100      # episodes an agent's skills are measured over
    least: int = 10        # episodes needed before an agent is compared with anyone
    sure: float = 3.0      # how many standard errors ahead a peer must be
    patience: int = 16     # meetings a lesson gets to show progress
    progress: float = 0.1  # the share of the gap to close in that time
    fade: float = 0.5      # what a lesson without progress multiplies its strength by
    recover: float = 0.05  # how much strength comes back per meeting without a lesson
    alike: float = 0.0     # copy less once two agents disagree on fewer moves than this; 0 is off
    first: bool = True     # a peer is also ahead at anything it has done lately and the learner hasn't
    by_skill: bool = True  # compare agents skill by skill, rather than on reward alone


@dataclass
class Lesson:
    teacher: str
    level: float          # how good the learner was at the skill when this stretch began
    before: List[float]   # the learner's latest rewards when the lesson began
    age: int = 0


def sureness(a: Sequence[float], b: Sequence[float]) -> float:
    """How many standard errors the mean of ``a`` lies above the mean of ``b``."""
    spread = float(np.std([*a, *b]))
    return 0.0 if spread == 0 else float(np.mean(a) - np.mean(b)) / (spread * math.sqrt(1 / len(a) + 1 / len(b)))


class SkillGate:
    """Decides who each agent copies, at what, and how strongly.

    A skill is anything the environment reports as ``unlocked`` in an agent's infos. Without such
    reports the only skill is the episode's reward. For each skill an agent has at most one teacher,
    who must be clearly ahead of it there, or have done something the learner hasn't managed lately. So when nobody is ahead, nobody copies.

    Every teacher starts at full strength. Strength halves each time a lesson brings no progress, goes
    to zero if the learner's reward clearly drops, and creeps back while there is no lesson, so that
    a teacher gets another, cautious, try. Each learner keeps its own record: what fails for one
    agent may work for another.
    """

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()
        # agent: (reward, skills shown, eligible skills or None, ineligible skills)
        self._episodes: Dict[str, deque] = {}
        self._running: Dict[str, Tuple[float, frozenset, frozenset | None, frozenset]] = {}
        self._skills: set = set()
        self._strength: Dict[Tuple[str, str, str], float] = {}  # learner, teacher, skill
        self._lessons: Dict[Tuple[str, str], Lesson] = {}  # learner, skill

    @staticmethod
    def _unpack_episode(ep: tuple) -> Tuple[float, frozenset, frozenset | None, frozenset]:
        if len(ep) == 2:
            return ep[0], ep[1], None, frozenset()
        return ep[0], ep[1], ep[2], ep[3]

    @staticmethod
    def _opportunity_from_info(info: Dict[str, Any]) -> Tuple[frozenset | None, frozenset]:
        eligible_raw = info.get("opportunities", info.get("eligible"))
        eligible = frozenset(eligible_raw) if eligible_raw is not None else None
        ineligible = frozenset(info.get("ineligible", ()))
        # Opportunity-aware multi_kill guard when an environment reports enemy count
        # (e.g. 1-enemy rooms cannot unlock multi_kill, so they must not dilute its rate).
        enemy_count = info.get("initial_enemies", info.get("enemy_count"))
        if enemy_count is not None and int(enemy_count) < 2:
            ineligible = ineligible | {"multi_kill"}
        return eligible, ineligible

    def watch(self, batch: Any) -> None:
        """Note the episodes in a batch of everyone's steps. Call once per meeting."""
        for t, rewards in enumerate(batch.rewards):
            for aid in batch.observations[t]:
                info = (batch.infos[t] if batch.infos else {}).get(aid, {})
                total, shown, eligible, ineligible = self._running.get(
                    aid, (0.0, frozenset(), None, frozenset())
                )
                total = total + info.get("raw_reward", rewards.get(aid, 0.0))
                shown = shown.union(info.get("unlocked", ()))
                step_elig, step_inelig = self._opportunity_from_info(info)
                if step_elig is not None:
                    eligible = step_elig if eligible is None else (eligible | step_elig)
                if step_inelig:
                    ineligible = ineligible | step_inelig
                if batch.terminated[t].get(aid) or batch.truncated[t].get(aid):
                    # Any skill unlocked during the episode necessarily had an opportunity.
                    final_elig = None if eligible is None else (eligible | shown)
                    final_inelig = ineligible - shown
                    self._episodes.setdefault(aid, deque(maxlen=self.config.window)).append(
                        (total, shown, final_elig, final_inelig)
                    )
                    self._skills |= shown
                    total, shown, eligible, ineligible = 0.0, frozenset(), None, frozenset()
                self._running[aid] = (total, shown, eligible, ineligible)

    def _levels(self, aid: str, skill: str) -> List[float]:
        episodes = self._episodes.get(aid, ())
        if skill == RETURN:
            return [self._unpack_episode(ep)[0] for ep in episodes]
        out: List[float] = []
        for ep in episodes:
            _, shown, eligible, ineligible = self._unpack_episode(ep)
            if skill not in shown:
                if eligible is not None and skill not in eligible:
                    continue
                if skill in ineligible:
                    continue
            out.append(float(skill in shown))
        return out

    def strength(self, aid: str, teacher: str, skill: str) -> float:
        return self._strength.get((aid, teacher, skill), 1.0)

    def _hurt(self, aid: str, lesson: Lesson) -> bool:
        now = self._levels(aid, RETURN)[-len(lesson.before):]
        return sureness(lesson.before, now) > self.config.sure

    def lessons(self, aid: str, disagreement: Dict[str, float] | None = None) -> List[Tuple[str, str, float]]:
        """(teacher, skill, strength) of everything this agent should copy now. Call once per agent per meeting.

        ``disagreement`` is, for each peer, the share of moves on which it and this agent differ.
        """
        c = self.config
        for key, value in self._strength.items():
            held = self._lessons.get((aid, key[2]))
            if key[0] == aid and (held is None or held.teacher != key[1]):
                self._strength[key] = min(1.0, value + c.recover)
        # A drop in reward counts against every teacher of the moment, as there is no telling whose fault it was
        for skill in [s for a, s in self._lessons if a == aid]:
            lesson = self._lessons[aid, skill]
            if self._hurt(aid, lesson):
                self._strength[aid, lesson.teacher, skill] = 0.0
                del self._lessons[aid, skill]

        plan = []
        for skill in sorted(self._skills) if c.by_skill and self._skills else [RETURN]:
            mine = self._levels(aid, skill)
            ahead = {}
            if len(mine) >= c.least:
                for peer in self._episodes:
                    theirs = self._levels(peer, skill)
                    if peer != aid and len(theirs) >= c.least and (
                            sureness(theirs, mine) > c.sure or c.first and max(theirs) > 0 == max(mine)):
                        ahead[peer] = float(np.mean(theirs))
            lesson = self._lessons.get((aid, skill))
            if lesson and lesson.teacher in ahead:
                lesson.age += 1
                if lesson.age >= c.patience:
                    level, key = float(np.mean(mine)), (aid, lesson.teacher, skill)
                    good = level - lesson.level >= c.progress * (ahead[lesson.teacher] - lesson.level)
                    self._strength[key] = min(1.0, self.strength(*key) * (1 / c.fade if good else c.fade))
                    lesson.level, lesson.age = level, 0
            chances = {p: self.strength(aid, p, skill) for p in ahead}
            best = max(chances.values(), default=0.0)
            # Stay with a teacher until it is no longer ahead, or another has proved far better
            if best > 0 and (not lesson or lesson.teacher not in ahead or best >= 2 * chances[lesson.teacher]):
                weights = np.array(list(chances.values())) ** 2
                teacher = list(chances)[np.random.choice(len(chances), p=weights / weights.sum())]
                lesson = Lesson(teacher, float(np.mean(mine)), self._levels(aid, RETURN)[-c.window // 3:])
            if best == 0 or not lesson:
                self._lessons.pop((aid, skill), None)
                continue
            self._lessons[aid, skill] = lesson
            strength = chances[lesson.teacher]
            if c.alike and disagreement:
                strength *= min(1.0, disagreement.get(lesson.teacher, 1.0) / c.alike)
            plan.append((lesson.teacher, skill, strength))
        return plan

    def state_dict(self) -> Dict[str, Any]:
        return {"episodes": {a: list(e) for a, e in self._episodes.items()}, "running": dict(self._running),
                "skills": sorted(self._skills), "strength": dict(self._strength),
                "lessons": {k: (x.teacher, x.level, x.before, x.age) for k, x in self._lessons.items()}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._episodes = {
            a: deque((self._unpack_episode(ep) for ep in e), maxlen=self.config.window)
            for a, e in state["episodes"].items()
        }
        self._running = {
            a: self._unpack_episode(v) for a, v in state["running"].items()
        }
        self._skills = set(state["skills"])
        self._strength = dict(state["strength"])
        self._lessons = {k: Lesson(*x) for k, x in state["lessons"].items()}


def leads_to(unlocked: Iterable[Iterable[str]], ends: Iterable[bool]) -> List[frozenset]:
    """For each step of one agent, the skills it unlocks there or later in the same episode."""
    out, later = [], frozenset()
    for names, end in reversed(list(zip(unlocked, ends))):
        later = (frozenset() if end else later).union(names)
        out.append(later)
    return out[::-1]
