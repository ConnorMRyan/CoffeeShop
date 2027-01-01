import numpy as np
import pytest

from core_marl import SharedExperienceBuffer
from core_marl.trust import EarnedTrust
from core_marl.experience_buffer import ExperienceBatch
from experiments.sharing_checks import add_row


def _lessons(trust, learner, teacher_says, results, teacher="t"):
    """Feed the learner's average after each meeting; return who it copied."""
    return [trust.teacher(learner, {learner: r, teacher: teacher_says}) for r in results]


def test_copies_only_agents_that_report_doing_better():
    trust = EarnedTrust()
    assert trust.teacher("me", {"me": 1.0, "worse": 0.5, "same": 1.0}) is None
    assert trust.teacher("me", {"me": 1.0, "worse": 0.5, "better": 2.0}) == "better"
    assert trust.teacher("newcomer", {"better": 2.0}) is None  # nothing to compare with yet


def test_teacher_gains_trust_when_copying_it_pays_off():
    trust = EarnedTrust()
    _lessons(trust, "me", 1.0, [0.0, 0.2, 0.6])
    assert trust.trust["t"] == 0.75


def test_unreachable_boast_loses_trust_when_patience_runs_out():
    trust = EarnedTrust(patience=5)
    _lessons(trust, "me", 5.0, [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    assert trust.trust["t"] < 0.5


def test_trained_agent_drops_a_harmful_teacher_quickly():
    np.random.seed(0)
    trust = EarnedTrust(patience=24)
    _lessons(trust, "me", 1.0, [0.0, 0.5, 0.97])  # learned from t
    trust.teacher("me", {"me": 0.97, "bad": 5.0, "t": 1.0})
    trust.teacher("me", {"me": 0.5, "bad": 5.0, "t": 1.0})
    assert trust.trust["bad"] == 0.25
    picks = [EarnedTrust.teacher(trust, f"x{i}", {f"x{i}": 0.0, "bad": 5.0, "t": 1.0}) for i in range(100)]
    assert picks.count("t") > 80


def test_slow_learner_hardly_hurts_a_proven_teacher():
    trust = EarnedTrust(patience=3)
    trust.trust["t"] = 0.99
    _lessons(trust, "slow", 1.0, [0.0, 0.0, 0.0, 0.0])
    assert trust.trust["t"] == pytest.approx(0.985, abs=0.001)


def test_learner_leaves_an_unproven_teacher_for_a_proven_one():
    trust = EarnedTrust()
    trust.trust["good"] = 0.05
    while trust.teacher("me", {"me": 0.0, "bad": 1.0, "good": 1.0}) != "bad":
        trust._lessons.clear()
    trust.trust["good"] = 1.0
    picks = set()
    for _ in range(20):
        picks.add(trust.teacher("me", {"me": 0.0, "bad": 1.0, "good": 1.0}))
    assert "good" in picks


def test_trust_survives_a_checkpoint():
    trust, other = EarnedTrust(), EarnedTrust()
    _lessons(trust, "me", 1.0, [0.0, 0.2, 0.6])
    other.load_state_dict(trust.state_dict())
    assert other.state_dict() == trust.state_dict()


def test_buffer_can_sample_one_agents_steps():
    buf, batch = SharedExperienceBuffer(), ExperienceBatch()
    obs = np.zeros(2, dtype=np.float32)
    for who in ("a", "b", "b"):
        add_row(batch, {who: obs}, {who: 0}, {who: 1.0}, {who: True}, {who: obs})
    buf.add([1.0] * 3, 0, batch)
    assert {k for row in buf.sample(30, source="a").actions for k in row} == {"a"}
    assert buf.sample(30, source="nobody").observations == []
