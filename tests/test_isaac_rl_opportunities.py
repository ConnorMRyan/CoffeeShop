"""Structural per-episode opportunity metadata for the Isaac adapter."""
from typing import NamedTuple

import numpy as np
import pytest

from utils.factory import make_env
from envs.isaac_rl import SKILL_MILESTONES


class Params(NamedTuple):
    rooms_per_episode: int = 1
    max_steps: int = 2


class State(NamedTuple):
    enemy_hp: np.ndarray
    tick: int


class Backend:
    OBS_DIM = 800
    DEFAULT_PARAMS = Params()

    @staticmethod
    def layout_bank(split):
        return [{"name": f"{split}-{i}", "count": n} for i, n in enumerate((1, 2, 0, 2))]

    @staticmethod
    def arrays(specs):
        return {"count": np.asarray([s["count"] for s in specs])}

    @staticmethod
    def reset_layout(layout, params):
        count = int(layout["count"])
        return State(np.asarray([10.] * count + [0.] * (3 - count)), 0), np.zeros(800, np.float32)

    @staticmethod
    def reset(key, params):
        return Backend.reset_layout({"count": 1}, params)

    @staticmethod
    def step(key, state, action, params):
        hp = state.enemy_hp.copy()
        alive = np.flatnonzero(hp > 0)
        if len(alive):
            hp[alive[0]] = 0.
        kills = float(bool(len(alive)))
        cleared = bool(len(alive) and not np.any(hp > 0))
        tick = state.tick + 1
        done = cleared or tick >= params.max_steps
        return State(hp, tick), np.zeros(800, np.float32), kills - .002, done, {
            "kills": kills, "damage_dealt": 10. * kills, "rooms_cleared": float(cleared),
            "terminated": cleared, "truncated": done and not cleared, "episode_success": float(cleared)
        }


def expected(n):
    return {"initial_enemies": n, "opportunities": [k for k in SKILL_MILESTONES
                                                        if n >= (2 if k == "multi_kill" else 1)]}


def assert_metadata(info, n):
    assert {k: info[k] for k in expected(n)} == expected(n)


def test_protocol_actual_count_persists_and_resets_independently():
    env = make_env("isaac_rl", {"n_agents": 2, "mode": "aim", "split": "dev", "backend": Backend})
    _, info = env.reset()
    assert_metadata(info["agent_0"], 1)
    assert_metadata(info["agent_1"], 2)
    # Returned lists are snapshots, never mutable internal episode metadata.
    info["agent_1"]["opportunities"].clear()
    _, reward, term, trunc, info = env.step({"agent_1": 0, "agent_0": 0})
    assert_metadata(info["agent_1"], 2)
    assert_metadata(info["agent_0"], 1)
    assert reward == {"agent_1": .998, "agent_0": .998}
    assert term == {"agent_1": False, "agent_0": True}
    assert trunc == {"agent_1": False, "agent_0": False}
    assert env.budget_summary()["total_env_steps"] == 2
    assert info["agent_0"]["unlocked"] == ["first_hit", "first_kill", "room_clear", "clean_clear"]
    # reset_agent returns obs only. Next step must still reveal new count, 0.
    env.reset_agent("agent_0")
    _, _, _, _, info = env.step({"agent_0": 0, "agent_1": 0})
    assert_metadata(info["agent_0"], 0)
    assert_metadata(info["agent_1"], 2)
    assert "multi_kill" in info["agent_1"]["unlocked"]
    assert env.budget_summary()["agent_env_steps"] == {"agent_0": 2, "agent_1": 2}
    _, info = env.reset()
    assert_metadata(info["agent_0"], 1)
    assert_metadata(info["agent_1"], 2)


@pytest.mark.parametrize("mode,rooms", [("floor", 1), ("ranged", 2)])
def test_unknown_or_multiroom_omits_metadata(mode, rooms):
    env = make_env("isaac_rl", {"n_agents": 1, "mode": mode, "backend": Backend,
                              "env_params": {"rooms_per_episode": rooms}})
    _, info = env.reset()
    assert "initial_enemies" not in info["agent_0"] and "opportunities" not in info["agent_0"]
    info = env.step({"agent_0": 0})[4]
    assert "initial_enemies" not in info["agent_0"] and "opportunities" not in info["agent_0"]


@pytest.mark.parametrize("mode", ["ranged", "aim"])
@pytest.mark.parametrize("batched", [True, False])
def test_real_counts_match_actual_initial_live_enemies(mode, batched):
    jax = pytest.importorskip("jax")
    pytest.importorskip("isaac_rl")
    env = make_env("isaac_rl", {"n_agents": 2, "mode": mode, "split": "dev",
                              "batched": batched, "seed": 17, "max_steps": 2})

    def count(aid):
        if batched:
            state = jax.tree.map(lambda a: a[env.agent_ids.index(aid)], env._batch_state)
        else:
            state = env._states[aid]
        return int(np.sum(np.asarray(state.enemy_hp) > 0))

    _, info = env.reset()
    counts = {aid: count(aid) for aid in env.agent_ids}
    for aid in env.agent_ids:
        assert_metadata(info[aid], counts[aid])
    _, _, _, _, info = env.step({"agent_1": 0})
    assert_metadata(info["agent_1"], counts["agent_1"])
    env.reset_agent("agent_0")
    counts["agent_0"] = count("agent_0")
    _, _, _, trunc, info = env.step({"agent_1": 0, "agent_0": 0})
    for aid in env.agent_ids:
        assert_metadata(info[aid], counts[aid])
    assert trunc["agent_1"] and not trunc["agent_0"]
    assert env.budget_summary()["agent_env_steps"] == {"agent_0": 1, "agent_1": 2}
    assert counts["agent_0"] == 1 and counts["agent_1"] == 1
    # Two-agent deterministic dev layout sequence: rows 0,2,4,6,8.
    # Row 8 is a two-enemy scenario; reset_agent returns no info.
    for _ in range(3):
        env.reset_agent("agent_0")
    assert count("agent_0") == 2
    _, _, _, _, info = env.step({"agent_0": 0})
    assert_metadata(info["agent_0"], 2)
    assert env.budget_summary()["agent_env_steps"] == {"agent_0": 2, "agent_1": 2}
