import numpy as np

from core_marl.experience_buffer import ExperienceBatch, SharedExperienceBuffer
from core_marl.gate import RETURN, GateConfig, SkillGate, leads_to

A, B = "a", "b"


def episodes(gate, **skills):
    """One-step episodes: for each agent, a list with what each episode unlocked. Each skill earns 1."""
    batch = ExperienceBatch()
    for i in range(len(next(iter(skills.values())))):
        batch.observations.append({a: 0 for a in skills})
        batch.rewards.append({a: float(len(s[i])) for a, s in skills.items()})
        batch.terminated.append({a: True for a in skills})
        batch.truncated.append({a: False for a in skills})
        batch.infos.append({a: {"unlocked": s[i]} for a, s in skills.items()})
    gate.watch(batch)


def test_nobody_copies_when_nobody_is_ahead():
    gate = SkillGate()
    episodes(gate, a=[["x"], []] * 20, b=[[], ["x"]] * 20)
    assert gate.lessons(A) == [] and gate.lessons(B) == []


def test_each_agent_copies_the_other_only_at_what_it_lacks():
    gate = SkillGate()
    episodes(gate, a=[["x"]] * 20, b=[["y"]] * 20)
    assert gate.lessons(A) == [(B, "y", 1.0)]
    assert gate.lessons(B) == [(A, "x", 1.0)]
    by_reward = SkillGate(GateConfig(by_skill=False))
    episodes(by_reward, a=[["x"]] * 20, b=[["y"]] * 20)
    assert by_reward.lessons(A) == []  # both earn the same


def test_one_first_success_counts_as_being_ahead():
    for first in (True, False):
        gate = SkillGate(GateConfig(first=first))
        episodes(gate, a=[[]] * 50, b=[["x"]] + [[]] * 49)
        assert bool(gate.lessons(A)) is first


def test_copying_fades_without_progress_and_comes_back_later():
    gate = SkillGate(GateConfig(patience=4, recover=0.1))
    episodes(gate, a=[[]] * 100, b=[["x"]] * 100)
    strengths = [gate.lessons(A)[0][2] for _ in range(13)]
    assert strengths[0] == 1.0 and strengths[-1] == 0.125
    episodes(gate, a=[["x"]] * 100, b=[["x"]] * 100)  # caught up
    assert gate.lessons(A) == []
    gate.lessons(A)
    assert np.isclose(gate.strength(A, B, "x"), 0.225)


def test_a_teacher_that_hurts_is_dropped_at_once():
    gate = SkillGate()
    episodes(gate, a=[["x"]] * 100, b=[["y"]] * 100)
    assert gate.lessons(A)
    episodes(gate, a=[[]] * 40, b=[["y"]] * 40)
    plan = gate.lessons(A)
    assert gate.strength(A, B, "y") == 0.0 and plan == []
    assert gate.lessons(A)[0][2] < 0.1  # a cautious second try


def test_alike_agents_copy_less_if_asked():
    gate = SkillGate(GateConfig(alike=0.3))
    episodes(gate, a=[[]] * 20, b=[["x"]] * 20)
    assert np.isclose(gate.lessons(A, {B: 0.15})[0][2], 0.5)


def test_without_skills_reward_is_the_skill():
    gate, batch = SkillGate(), ExperienceBatch()
    for _ in range(20):
        batch.observations.append({A: 0, B: 0})
        batch.rewards.append({A: 0.0, B: 1.0})
        batch.terminated.append({A: True, B: True})
        batch.truncated.append({A: False, B: False})
    gate.watch(batch)
    assert gate.lessons(A) == [(B, RETURN, 1.0)]


def test_only_steps_before_the_unlocking_lead_to_a_skill():
    assert leads_to([(), ["x"], (), ["y"], ()], [False, False, True, False, False]) == [
        {"x"}, {"x"}, set(), {"y"}, set()]


def test_the_buffer_can_draw_one_skill():
    buffer, batch = SharedExperienceBuffer(), ExperienceBatch()
    for i, skills in enumerate([{"x"}, {"y"}, None]):
        for name, value in (("observations", i), ("actions", i), ("rewards", 0.0), ("terminated", False),
                            ("truncated", False), ("next_observations", i)):
            getattr(batch, name).append({A: value})
        batch.infos.append({A: {"leads_to": skills}} if skills else {})
    buffer.add([1.0] * 3, 0, batch)
    assert {o[A] for o in buffer.sample(20, skill="y").observations} == {1}
    assert not buffer.sample(20, skill="z").observations


def test_a_saved_gate_carries_on():
    gate = SkillGate()
    episodes(gate, a=[[]] * 20, b=[["x"]] * 20)
    gate.lessons(A)
    other = SkillGate()
    other.load_state_dict(gate.state_dict())
    assert other.state_dict() == gate.state_dict() and other.lessons(A) == gate.lessons(A)


def _episodes_with_info(gate, **agent_episodes):
    """One-step episodes where each entry is a full info dict per episode."""
    batch = ExperienceBatch()
    n = len(next(iter(agent_episodes.values())))
    for i in range(n):
        batch.observations.append({a: 0 for a in agent_episodes})
        batch.rewards.append({a: float(len(eps[i].get("unlocked", ()))) for a, eps in agent_episodes.items()})
        batch.terminated.append({a: True for a in agent_episodes})
        batch.truncated.append({a: False for a in agent_episodes})
        batch.infos.append({a: eps[i] for a, eps in agent_episodes.items()})
    gate.watch(batch)


def test_opportunity_aware_multi_kill_ignores_single_enemy_episodes():
    # Agent A sees 10 two-enemy rooms and gets multi_kill in 8 (80%), plus 30 one-enemy rooms.
    # Agent B sees 40 two-enemy rooms and gets multi_kill in 32 (80%).
    # Raw rates differ massively (20% vs 80%), but per-opportunity rates are identical (80% vs 80%).
    a_eps = (
        [{"unlocked": ["multi_kill"], "initial_enemies": 2}] * 8
        + [{"unlocked": [], "initial_enemies": 2}] * 2
        + [{"unlocked": [], "initial_enemies": 1}] * 30
    )
    b_eps = (
        [{"unlocked": ["multi_kill"], "initial_enemies": 2}] * 32
        + [{"unlocked": [], "initial_enemies": 2}] * 8
    )
    gate = SkillGate(GateConfig(least=10, sure=2.0))
    _episodes_with_info(gate, a=a_eps, b=b_eps)
    assert gate.lessons(A) == [] and gate.lessons(B) == []


def test_opportunity_aware_multi_kill_requires_least_eligible_episodes_and_detects_real_gap():
    # Agent A only had 5 two-enemy rooms (< least=10) despite 30 total episodes -> no comparison yet.
    a_few = [{"unlocked": [], "opportunities": ("first_kill", "multi_kill")}] * 5 + [
        {"unlocked": ["first_kill"], "opportunities": ("first_kill",)}
    ] * 25
    b_many = [{"unlocked": ["first_kill", "multi_kill"], "opportunities": ("first_kill", "multi_kill")}] * 30
    gate = SkillGate(GateConfig(least=10, sure=2.0, first=True))
    _episodes_with_info(gate, a=a_few, b=b_many)
    assert all(skill != "multi_kill" for _, skill, _ in gate.lessons(A))

    # Add 5 more eligible 2-enemy episodes where A still fails multi_kill -> now A has 10 eligible
    # episodes (0% vs 100%) and copies B on multi_kill.
    _episodes_with_info(
        gate,
        a=[{"unlocked": [], "opportunities": ("first_kill", "multi_kill")}] * 5,
        b=[{"unlocked": ["first_kill", "multi_kill"], "opportunities": ("first_kill", "multi_kill")}] * 5,
    )
    assert (B, "multi_kill", 1.0) in gate.lessons(A)


def test_ineligible_flag_and_legacy_state_dict_compatibility():
    gate = SkillGate(GateConfig(least=5, sure=2.0))
    # Explicit ineligible=("multi_kill",) excludes those episodes from multi_kill only.
    _episodes_with_info(
        gate,
        a=[{"unlocked": [], "ineligible": ("multi_kill",)}] * 10
        + [{"unlocked": [], "ineligible": ()}] * 5,
        b=[{"unlocked": ["multi_kill"], "ineligible": ()}] * 15,
    )
    assert (B, "multi_kill", 1.0) in gate.lessons(A)

    # Legacy 2-tuple checkpoint format still loads cleanly.
    legacy_state = {
        "episodes": {A: [(0.0, frozenset())] * 15, B: [(1.0, frozenset({"x"}))] * 15},
        "running": {A: (0.0, frozenset()), B: (0.0, frozenset())},
        "skills": ["x"],
        "strength": {},
        "lessons": {},
    }
    restored = SkillGate(GateConfig(least=10))
    restored.load_state_dict(legacy_state)
    assert restored.lessons(A) == [(B, "x", 1.0)]
