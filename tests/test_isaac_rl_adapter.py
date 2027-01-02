"""Unit and integration tests for the CoffeeShop Isaac-RL adapter."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from envs.isaac_rl import (
    ACTION_DIMS,
    SKILL_MILESTONES,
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


class _MilestoneBackend:
    """Deterministic multi-enemy backend for testing all 5 Isaac skill milestones."""

    OBS_DIM = 800
    ACTION_DIMS = ACTION_DIMS
    Params = _MockParams
    DEFAULT_PARAMS = _MockParams(max_steps=8)

    @staticmethod
    def reset(key, params=_MockParams(max_steps=8)):
        state = _MockState(tick=0, pos=0.0, target=0.0, done=False)
        return state, np.zeros(800, dtype=np.float32)

    @staticmethod
    def step(key, state: _MockState, action, params=_MockParams(max_steps=8)):
        # action=(move, aim, bomb):
        #   aim=1 -> hit (damage_dealt=3.5)
        #   aim=2 -> kill 1 enemy (damage_dealt=3.5, kills=1)
        #   aim=3 -> clear room with 1 more kill (damage_dealt=3.5, kills=1, rooms_cleared=1, won)
        #   move=2 -> take 0.5 damage
        move, aim, _ = int(action[0]), int(action[1]), int(action[2])
        dmg_taken = 0.5 if move == 2 else 0.0
        dmg_dealt = 3.5 if aim in (1, 2, 3) else 0.0
        kills = 1.0 if aim in (2, 3) else 0.0
        cleared = 1.0 if aim == 3 else 0.0
        won = aim == 3
        next_tick = state.tick + 1
        truncated = (not won) and (next_tick >= params.max_steps)
        done = won or truncated
        next_state = _MockState(tick=next_tick, pos=state.pos, target=state.target, done=done)
        # Raw reward depends only on combat outcome; milestones must never modify it.
        raw_reward = 0.025 * dmg_dealt + 1.0 * kills + 5.0 * cleared - 1.0 * dmg_taken - 0.002
        info = {
            "kills": kills,
            "rooms_cleared": cleared,
            "damage_taken": dmg_taken,
            "damage_dealt": dmg_dealt,
            "episode_success": 1.0 if won else 0.0,
            "terminated": won,
            "truncated": truncated,
        }
        return next_state, np.zeros(800, dtype=np.float32), raw_reward, done, info


def test_skill_milestones_unlock_once_reset_per_episode_and_do_not_change_rewards():
    env = IsaacRLWrapper(n_agents=2, allow_bombs=False, max_steps=8, backend=_MilestoneBackend)
    assert tuple(env.achievements) == SKILL_MILESTONES
    env.reset(seed=0)

    hit_act = encode_action(0, 1, 0, allow_bombs=False)
    kill_act = encode_action(0, 2, 0, allow_bombs=False)
    clear_act = encode_action(0, 3, 0, allow_bombs=False)
    hurt_hit_act = encode_action(2, 1, 0, allow_bombs=False)

    # Step 1: agent_0 hits cleanly; agent_1 hits while taking damage.
    _, r1, t1, tr1, i1 = env.step({"agent_0": hit_act, "agent_1": hurt_hit_act})
    assert i1["agent_0"]["unlocked"] == ["first_hit"]
    assert i1["agent_1"]["unlocked"] == ["first_hit"]
    assert "achievements" not in i1["agent_0"]
    assert r1["agent_0"] == pytest.approx(0.025 * 3.5 - 0.002)
    assert r1["agent_1"] == pytest.approx(0.025 * 3.5 - 1.0 * 0.5 - 0.002)

    # Step 2: repeated hit does NOT re-emit first_hit; first kill unlocks first_kill only.
    _, r2, _, _, i2 = env.step({"agent_0": kill_act, "agent_1": hit_act})
    assert i2["agent_0"]["unlocked"] == ["first_kill"]
    assert i2["agent_1"]["unlocked"] == []
    assert r2["agent_0"] == pytest.approx(0.025 * 3.5 + 1.0 - 0.002)
    assert r2["agent_1"] == pytest.approx(0.025 * 3.5 - 0.002)

    # Step 3: agent_0 clears cleanly with 2nd kill -> multi_kill + room_clear + clean_clear.
    # agent_1 clears after taking damage on step 1 -> first_kill + room_clear, NO clean_clear.
    _, r3, t3, _, i3 = env.step({"agent_0": clear_act, "agent_1": clear_act})
    assert t3["agent_0"] and t3["agent_1"]
    assert i3["agent_0"]["unlocked"] == ["multi_kill", "room_clear", "clean_clear"]
    assert i3["agent_0"]["achievements"] == sorted(SKILL_MILESTONES)
    assert i3["agent_1"]["unlocked"] == ["first_kill", "room_clear"]
    assert "clean_clear" not in i3["agent_1"]["achievements"]
    assert r3["agent_0"] == pytest.approx(0.025 * 3.5 + 1.0 + 5.0 - 0.002)
    assert r3["agent_1"] == pytest.approx(0.025 * 3.5 + 1.0 + 5.0 - 0.002)

    # Reset ONLY agent_0: agent_0 can unlock first_hit again; agent_1's state stays isolated.
    env.reset_agent("agent_0")
    _, _, _, _, i4 = env.step({"agent_0": hit_act})
    assert i4["agent_0"]["unlocked"] == ["first_hit"]

    # Full reset clears milestones for every agent.
    env.reset(seed=1)
    _, _, _, _, i5 = env.step({"agent_0": hit_act, "agent_1": hit_act})
    assert i5["agent_0"]["unlocked"] == ["first_hit"]
    assert i5["agent_1"]["unlocked"] == ["first_hit"]
    env.close()


def test_skill_milestones_integrate_with_skill_gate_and_episode_log(tmp_path):
    from core_marl.experience_buffer import ExperienceBuffer
    from core_marl.gate import GateConfig, SkillGate, leads_to
    from utils.episodes import EpisodeLog

    env = IsaacRLWrapper(n_agents=2, allow_bombs=False, max_steps=4, backend=_MilestoneBackend)
    obs, _ = env.reset(seed=0)
    buf = ExperienceBuffer(capacity=100)
    gate = SkillGate(GateConfig(least=2, sure=1.0, first=True, by_skill=True))
    ep_log = EpisodeLog(tmp_path / "episodes.jsonl", achievements=env.achievements)

    clear_act = encode_action(0, 3, 0, allow_bombs=False)
    idle_act = encode_action(0, 0, 0, allow_bombs=False)

    # Run 3 episodes: agent_0 clears cleanly every time; agent_1 stays idle until truncation.
    step_num = 0
    for _ in range(12):
        step_num += 1
        actions = {"agent_0": clear_act, "agent_1": idle_act}
        next_obs, rewards, term, trunc, infos = env.step(actions)
        done = {aid: term[aid] or trunc[aid] for aid in env.agent_ids}
        ep_log.add(step_num, rewards, done, infos)
        buf.add(obs, actions, rewards, term, trunc, next_obs, infos)
        obs = dict(next_obs)
        for aid, finished in done.items():
            if finished:
                obs[aid] = env.reset_agent(aid)

    batch = buf.export()
    gate.watch(batch)
    lessons = gate.lessons("agent_1")
    lesson_skills = {skill for teacher, skill, strength in lessons if teacher == "agent_0" and strength > 0}
    assert {"first_hit", "first_kill", "room_clear", "clean_clear"}.issubset(lesson_skills)

    # Verify leads_to tags agent_0's steps with the unlocked milestones.
    a0_unlocked = [info["agent_0"]["unlocked"] for info in batch.infos]
    a0_ends = [t["agent_0"] or tr["agent_0"] for t, tr in zip(batch.terminated, batch.truncated)]
    tagged = leads_to(a0_unlocked, a0_ends)
    assert any("clean_clear" in skills for skills in tagged)

    # EpisodeLog records achievements cleanly without error.
    summary = ep_log.summary()
    assert summary["crafter_score"] > 0.0
    env.close()
