"""Unit and integration tests for the CoffeeShop Isaac-RL adapter."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from envs.isaac_rl import (
    ACTION_DIMS,
    IsaacRLWrapper,
    decode_action,
    encode_action,
)
from utils.factory import make_env


class _MockParams(NamedTuple):
    max_steps: int = 12


class _MockState(NamedTuple):
    tick: int
    pos: float
    target: float
    done: bool


class _MockIsaacBackend:
    """Pure-NumPy protocol stub matching the isaac_rl v1 contract (OBS_DIM=800)."""

    OBS_DIM = 800
    ACTION_DIMS = ACTION_DIMS
    Params = _MockParams
    DEFAULT_PARAMS = _MockParams()

    @staticmethod
    def layout_bank(split: str):
        offset = {"train": 0.0, "dev": 10.0, "test": 20.0}[split]
        return [{"name": f"mock-{split}-{i}", "target": offset + i} for i in range(4)]

    @staticmethod
    def arrays(specs):
        return {"target": np.asarray([s["target"] for s in specs], dtype=np.float32)}

    @classmethod
    def _obs(cls, s: _MockState) -> np.ndarray:
        v = np.zeros(cls.OBS_DIM, dtype=np.float32)
        v[0] = s.pos
        v[1] = s.target
        v[2] = float(s.tick)
        v[-16:] = 1.0
        return v

    @classmethod
    def reset(cls, key, params=_MockParams()):
        target = float((int(key) % 7) + 1)
        s = _MockState(tick=0, pos=0.0, target=target, done=False)
        return s, cls._obs(s)

    @classmethod
    def reset_layout(cls, layout, params=_MockParams()):
        s = _MockState(tick=0, pos=0.0, target=float(layout["target"]), done=False)
        return s, cls._obs(s)

    @classmethod
    def step(cls, key, state: _MockState, action, params=_MockParams()):
        if state.done:
            return state, cls._obs(state), 0.0, True, {"terminated": True, "truncated": False, "episode_success": 0.0}
        move, aim, bomb = int(action[0]), int(action[1]), int(action[2])
        next_pos = state.pos + (1.0 if move == 1 else (-1.0 if move == 2 else 0.0))
        next_tick = state.tick + 1
        won = aim == 1 and next_pos >= 2.0
        truncated = (not won) and (next_tick >= params.max_steps)
        done = won or truncated
        next_state = _MockState(tick=next_tick, pos=next_pos, target=state.target, done=done)
        reward = 3.0 if won else (-0.002 + 0.1 * float(aim == 1) + 0.05 * float(bomb))
        info = {
            "kills": 1.0 if won else 0.0,
            "rooms_cleared": 1.0 if won else 0.0,
            "damage_taken": 0.0,
            "damage_dealt": 3.5 if aim == 1 else 0.0,
            "episode_success": 1.0 if won else 0.0,
            "terminated": won,
            "truncated": truncated,
        }
        return next_state, cls._obs(next_state), reward, done, info


def test_action_encode_decode_bijection():
    for allow_bombs, total in ((True, 90), (False, 45)):
        seen = set()
        for idx in range(total):
            triple = decode_action(idx, allow_bombs=allow_bombs)
            assert encode_action(*triple, allow_bombs=allow_bombs) == idx
            seen.add(triple)
        assert len(seen) == total

    assert decode_action([3, 4, 1], allow_bombs=True) == (3, 4, 1)
    assert decode_action([3, 4, 1], allow_bombs=False) == (3, 4, 0)
    with pytest.raises(ValueError):
        decode_action(45, allow_bombs=False)
    with pytest.raises(ValueError):
        decode_action(90, allow_bombs=True)
    with pytest.raises(ValueError):
        encode_action(0, 0, 1, allow_bombs=False)


def test_wrapper_contract_independent_resets_and_budget():
    env = make_env(
        "isaac_rl",
        {"n_agents": 3, "allow_bombs": False, "seed": 7, "max_steps": 4, "backend": _MockIsaacBackend},
    )
    assert env.independent_episodes is True
    assert env.obs_space.shape == (800,)
    assert env.act_space.n == 45

    obs, infos = env.reset(seed=7)
    assert list(obs.keys()) == ["agent_0", "agent_1", "agent_2"]
    assert all(o.shape == (800,) and o.dtype == np.float32 for o in obs.values())
    assert env.get_global_obs().shape == (2400,)

    # Agent 0 wins in 2 steps (move=1, aim=1); Agent 1 stays idle; Agent 2 moves left.
    win_act = encode_action(1, 1, 0, allow_bombs=False)
    idle_act = encode_action(0, 0, 0, allow_bombs=False)
    left_act = encode_action(2, 0, 0, allow_bombs=False)

    obs1, rew1, term1, trunc1, info1 = env.step({"agent_0": win_act, "agent_1": idle_act, "agent_2": left_act})
    assert not any(term1.values()) and not any(trunc1.values())
    a1_pos_before = float(obs1["agent_1"][0])
    a1_target_before = float(obs1["agent_1"][1])

    obs2, rew2, term2, trunc2, info2 = env.step({"agent_0": win_act, "agent_1": idle_act, "agent_2": left_act})
    assert term2["agent_0"] is True and info2["agent_0"]["won"] is True
    assert term2["agent_1"] is False

    # Reset ONLY agent_0 — agent_1's observation & target must remain completely untouched.
    new_a0 = env.reset_agent("agent_0")
    assert new_a0[2] == 0.0  # tick reset to 0
    obs3, _, _, _, _ = env.step({"agent_0": idle_act, "agent_1": idle_act})
    assert float(obs3["agent_1"][0]) == a1_pos_before
    assert float(obs3["agent_1"][1]) == a1_target_before
    assert float(obs3["agent_1"][2]) == 3.0

    # Budget accounting tracks exact per-agent env steps and outcomes.
    budget = env.budget_summary()
    assert budget["agent_env_steps"] == {"agent_0": 3, "agent_1": 3, "agent_2": 2}
    assert budget["total_env_steps"] == 8
    assert budget["episodes_completed"]["agent_0"] == 1
    assert budget["episodes_succeeded"]["agent_0"] == 1
    env.close()


def test_disjoint_dev_and_test_splits():
    dev_env = IsaacRLWrapper(n_agents=2, split="dev", backend=_MockIsaacBackend)
    test_env = IsaacRLWrapper(n_agents=2, split="test", backend=_MockIsaacBackend)
    dev_obs, dev_info = dev_env.reset(seed=0)
    test_obs, test_info = test_env.reset(seed=0)
    assert dev_info["agent_0"]["split"] == "dev"
    assert test_info["agent_0"]["split"] == "test"
    assert dev_obs["agent_0"][1] != test_obs["agent_0"][1]
    assert dev_info["agent_0"]["layout_name"] != dev_info["agent_1"]["layout_name"]


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="Unknown isaac_rl mode"):
        IsaacRLWrapper(mode="nonexistent_mode")


def test_validation_error_paths_and_bombs_enabled():
    with pytest.raises(ValueError, match="n_agents"):
        IsaacRLWrapper(n_agents=0, backend=_MockIsaacBackend)
    with pytest.raises(ValueError, match="split"):
        IsaacRLWrapper(split="bogus", backend=_MockIsaacBackend)

    env = IsaacRLWrapper(n_agents=2, allow_bombs=True, max_steps=2, backend=_MockIsaacBackend)
    assert env.obs_dim == 800
    assert env.action_dim == 90
    assert env.get_global_obs().shape == (1600,)
    with pytest.raises(RuntimeError, match="reset"):
        env.step({"agent_0": 0})
    env.reset(seed=3)
    with pytest.raises(KeyError, match="Unknown agent_id"):
        env.reset_agent("agent_99")
    with pytest.raises(KeyError, match="Unknown agent_id"):
        env.step({"agent_99": 0})

    # Verify bomb action + truncation at max_steps=2
    act = encode_action(0, 0, 1, allow_bombs=True)
    _, r1, t1, tr1, _ = env.step({"agent_0": act, "agent_1": act})
    assert r1["agent_0"] > 0 and not t1["agent_0"] and not tr1["agent_0"]
    _, _, t2, tr2, _ = env.step({"agent_0": act, "agent_1": act})
    assert not t2["agent_0"] and tr2["agent_0"]
    assert env.budget_summary()["episodes_completed"]["agent_0"] == 1
    assert env.budget_summary()["episodes_succeeded"]["agent_0"] == 0
    env.close()


def test_missing_isaac_rl_raises_helpful_import_error(monkeypatch):
    import importlib

    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "jax" or name.startswith("isaac_rl"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match="IsaacRLWrapper requires"):
        IsaacRLWrapper(mode="ranged")
