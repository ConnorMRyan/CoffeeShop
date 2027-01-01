import pytest

from envs.rare_exit.wrapper import LONG_REWARD, SHORT_REWARD, RareExitWrapper

UP, RIGHT, DOWN, LEFT = range(4)


def walk(env, moves):
    env.reset()
    for m in moves:
        _, rew, term, trunc, info = env.step({"agent_0": m})
        if term["agent_0"] or trunc["agent_0"]:
            break
    return rew["agent_0"], info["agent_0"]["exit"]


@pytest.mark.parametrize("bridge", [2, 3, 4, 5])
def test_straight_up_reaches_the_short_exit(bridge):
    env = RareExitWrapper(f"bridge{bridge}", n_agents=1)
    assert walk(env, [UP] * (bridge + 1)) == (SHORT_REWARD, "short")


def test_straight_down_reaches_the_long_exit():
    env = RareExitWrapper("bridge4", n_agents=1)
    assert walk(env, [DOWN] * 7) == (LONG_REWARD, "long")


def test_stepping_off_the_bridge_ends_the_episode_with_nothing():
    env = RareExitWrapper("bridge4", n_agents=1)
    assert walk(env, [UP, LEFT]) == (0.0, "fell")


def test_walls_at_the_start_do_nothing_and_time_runs_out():
    env = RareExitWrapper("bridge4", n_agents=1)
    assert walk(env, [LEFT] * env.max_steps) == (0.0, "timeout")


def test_agents_have_their_own_copies():
    env = RareExitWrapper("bridge4", n_agents=2)
    env.reset()
    env.step({"agent_0": DOWN})
    assert env._pos["agent_1"] == env.start != env._pos["agent_0"]
