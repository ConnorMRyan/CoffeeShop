import pytest

from core_marl.openness import LearnedOpenness, OpennessConfig

STEADY, UNSETTLED = [0.5, 0.6], [0.0, 1.0]


def test_rises_while_values_are_unsettled_and_falls_once_they_settle():
    openness = LearnedOpenness()
    assert openness.update(UNSETTLED, [1.0]) > 0.5
    assert openness.update(STEADY, [1.0]) == pytest.approx(0.5)
    assert openness.update(STEADY, [1.0]) < 0.5


def test_a_bad_mediator_critic_stops_the_rise_but_not_the_fall():
    openness = LearnedOpenness()
    assert openness.update(UNSETTLED, [1.0], critic_loss=2.0) == 0.5
    assert openness.update(STEADY, [1.0], critic_loss=2.0) < 0.5


def test_stays_within_its_limits():
    openness = LearnedOpenness(OpennessConfig(rate=5.0))
    assert openness.update(UNSETTLED, [1.0]) == pytest.approx(0.75)
    assert openness.update(STEADY, [1.0]) == pytest.approx(0.05)


def test_stuck_without_reward_goes_back_to_the_start():
    openness = LearnedOpenness(OpennessConfig(rate=1.0))
    openness.update(STEADY, [1.0])
    assert openness.update([0.1, 0.1], [0.0]) == pytest.approx(0.5)


@pytest.mark.parametrize("world", ["clean", "trap"])
def test_runs_use_the_learned_openness(world):
    from experiments.openness_test import run
    learned = run(world, 0, 512, learn=OpennessConfig(rate=0.5))
    assert len(learned["omegas"]) == 2
    assert learned["omegas"][0] != learned["omegas"][1]
