import numpy as np
import pytest

from core_marl.trajectory_pool import Trajectory, TrajectoryPool
from envs.two_routes.wrapper import VARIANTS, TwoRoutesWrapper, demonstrate
from experiments.two_routes import RouteClassifier, route_taken, run
from utils.factory import make_env


@pytest.mark.parametrize("variant", VARIANTS)
def test_both_routes_win_and_are_equally_long(variant):
    env = make_env("two_routes", {"variant": variant, "seed": 0})
    left, right = demonstrate(env, 0), demonstrate(env, 1)
    assert len(left) == len(right) == env.shortest
    assert left[0][0].shape == env.obs_space.shape


def test_start_cell_is_where_the_demonstrations_disagree():
    env = TwoRoutesWrapper("maze")
    left, right = dict(_by_cell(env, 0)), dict(_by_cell(env, 1))
    shared = set(left) & set(right)
    assert len(shared) == 1  # only the start: after one step the cell gives the route away
    assert left[shared.pop()] != right[int(np.flatnonzero(demonstrate(env, 1)[0][0])[0])]


def _by_cell(env, route):
    return [(int(np.flatnonzero(o)[0]), a) for o, a in demonstrate(env, route)]


def test_fog_hides_which_side_the_agent_is_on():
    env = TwoRoutesWrapper("fog")
    left, right = demonstrate(env, 0), demonstrate(env, 1)
    # Second step: already on different sides, same view, opposite correct moves.
    assert np.array_equal(left[1][0], right[1][0])
    assert left[1][1] != right[1][1]


def test_steering_straight_ahead_crashes():
    env = TwoRoutesWrapper("steer", n_agents=1, seed=0)
    env.reset()
    done = False
    while not done:
        _, rew, term, _, info = env.step({"agent_0": 0.0})
        done = term["agent_0"]
    assert info["agent_0"]["crashed"] and rew["agent_0"] == 0


@pytest.mark.parametrize("aid, safe", [("agent_0", 1), ("agent_1", 0)])
def test_trap_shuts_one_route_for_each_half_of_the_agents(aid, safe):
    env = TwoRoutesWrapper("trap", n_agents=2)
    for route in (0, 1):
        env.reset_agent(aid)
        done = False
        while not done:
            _, rew, term, _, info = env.step({aid: env.expert_action(aid, route)})
            done = term[aid]
        assert info[aid]["won"] == rew[aid] == (route == safe)
        assert info[aid]["crashed"] == (route != safe)


def test_episode_is_cut_off_at_the_time_limit():
    env = TwoRoutesWrapper("maze", n_agents=1)
    env.reset()
    for _ in range(env.max_steps):
        _, _, term, trunc, _ = env.step({"agent_0": 2})  # push into the wall
    assert trunc["agent_0"] and not term["agent_0"]


def _traj(strategy, length, ret=1.0):
    return Trajectory(strategy, [(np.zeros(2), strategy)] * length, ret)


def test_pool_keeps_best_episodes_and_never_drops_a_strategy():
    pool = TrajectoryPool(capacity=2)
    pool.add(_traj(0, 5))
    for length in (9, 7, 3):
        pool.add(_traj(1, length))
    pool.add(_traj(1, 1, ret=0.0))  # short, but failed
    assert len(pool) == 3
    assert [len(t.steps) for t in pool._groups[1]] == [3, 7]
    _, acts, tags = pool.sample(200, np.random.default_rng(0))
    assert set(tags) == {0, 1}
    assert np.array_equal(acts, tags)


def test_empty_pool_refuses_to_sample():
    with pytest.raises(ValueError):
        TrajectoryPool().sample(1, np.random.default_rng(0))


@pytest.mark.parametrize("variant", VARIANTS)
def test_route_classifier_recognises_fresh_episodes(variant):
    env = TwoRoutesWrapper(variant, seed=0)
    judge = RouteClassifier([(r, demonstrate(env, r)) for r in (0, 1) * 4], variant != "steer", seed=0)
    assert judge.right(demonstrate(env, 1)) > 0.9
    assert judge.right(demonstrate(env, 0)) < 0.1


def test_route_taken_is_the_side_strayed_to_furthest():
    assert route_taken([4, 3, 2, 3, 4]) == 0
    assert route_taken([4, 3, 4, 5, 6, 5]) == 1


def _run(arm, **kwargs):
    return run(**{**dict(variant="fog", arm=arm, seed=0, steps=512, size=5, n_agents=2, omega=0.1, ppo=True), **kwargs})


@pytest.mark.parametrize("arm", ["one-teacher", "trust", "trust-mixed", "relabel", "reward", "learned"])
def test_followup_arms_run(arm):
    row = _run(arm)
    assert len(row["sampled"]["right_share"]) == (2 if "trust" in arm or arm == "one-teacher" else 4)


def test_trust_teachers_are_demonstrators_or_other_agents():
    row = _run("trust", ppo=False)
    for picks in row["teachers"]:
        assert all(p in (None, "demo_0", "demo_1") for p in picks)  # when only copying, agents don't share


def test_seed_only_copies_nothing_after_the_warmup():
    """With sharing off after the warmup, openness can no longer change anything."""
    a, b = (_run("tagged", warmup=0, seed_only=True, omega=w)["sampled"] for w in (0.1, 0.9))
    assert a == b
