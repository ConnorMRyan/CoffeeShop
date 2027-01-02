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


def test_report_compares_the_rule_with_the_best_fixed_setting(capsys):
    from experiments.openness_test import WORLDS, report
    wins = {"fixed-0.2": 0.3, "fixed-0.5": 0.5, "paper": 0.4, "fast": 0.7, "high": 0.5}
    rows = [{"world": w, "seed": s, "arm": a, "during": x, "end": x, "omegas": [[0.5], [0.4]]}
            for w in WORLDS for s in range(4) for a, x in wins.items()]
    report(rows)
    lines = [x.split() for x in capsys.readouterr().out.splitlines()]
    assert ["fixed-0.5"] + ["50.0%"] * 6 in lines
    assert [x for x in lines if x[:3] == ["clean", "fast", "vs"]][0][3:5] == ["fixed-0.5", "+20.0"]


def test_timed_twins_follow_the_rules_average_openness():
    from experiments.openness_test import timed_jobs
    rows = [{"world": w, "arm": a, "omegas": [[0.5, 0.7], [0.1, 0.3]]} for w in ("clean", "trap") for a in ("fast", "high")]
    jobs = timed_jobs(rows, seeds=1, steps=512, bc_lr=4e-3)
    timetables = [j[4] for j in jobs if j[2].endswith("-timed")]
    assert len(timetables) == 10
    assert all(t == pytest.approx([0.6, 0.2]) for t in timetables)
