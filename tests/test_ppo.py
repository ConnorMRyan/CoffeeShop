"""Unit tests for RolloutBuffer capacity safety and PPOAgent update numerics."""
import copy
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agents.ppo import PPOAgent, PPOConfig, RolloutBuffer
from scripts.train import make_agent


def test_rollout_buffer_raises_on_overflow_instead_of_dropping():
    buf = RolloutBuffer(capacity=4, obs_shape=(3,))
    obs = np.zeros(3, dtype=np.float32)
    for _ in range(4):
        buf.store(obs, 0, 1.0, 0.5, -0.7, False)
    assert len(buf) == 4

    with pytest.raises(RuntimeError, match="RolloutBuffer capacity"):
        buf.store(obs, 0, 1.0, 0.5, -0.7, False)


def test_rollout_buffer_rejects_non_positive_capacity():
    with pytest.raises(ValueError, match="positive"):
        RolloutBuffer(capacity=0, obs_shape=(3,))


def test_ppo_single_step_rollout_keeps_losses_and_weights_finite():
    torch.manual_seed(0)
    obs_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
    act_space = gym.spaces.Discrete(3)
    agent = PPOAgent(
        obs_space,
        act_space,
        PPOConfig(hidden_size=16, update_epochs=2, minibatch_size=4),
    )

    obs = np.array([0.2, -0.4, 0.1, 0.8], dtype=np.float32)
    act = agent.act({"a0": obs})["a0"]
    agent.store_transition("a0", obs, act["action"], 1.5, act["val"], act["logp"], False)

    losses = agent.update(last_vals={"a0": 0.25})
    assert math.isfinite(losses["loss_policy"])
    assert math.isfinite(losses["loss_value"])
    for param in agent.model.parameters():
        assert torch.isfinite(param).all()


def test_ppo_respects_custom_buffer_capacity_above_4096():
    obs_space = gym.spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)
    act_space = gym.spaces.Discrete(2)
    agent = PPOAgent(obs_space, act_space, PPOConfig(buffer_capacity=4100))

    obs = np.zeros(2, dtype=np.float32)
    for _ in range(4100):
        agent.store_transition("a0", obs, 0, 0.0, 0.0, -0.69, False)

    assert len(agent.buffers["a0"]) == 4100
    with pytest.raises(RuntimeError, match="4100"):
        agent.store_transition("a0", obs, 0, 0.0, 0.0, -0.69, False)


def test_make_agent_sizes_buffer_capacity_for_large_horizon():
    obs_space = gym.spaces.Box(0.0, 1.0, shape=(4,), dtype=np.float32)
    act_space = gym.spaces.Discrete(3)
    agent_cfg = OmegaConf.create({
        "lr": 3e-4,
        "gamma": 0.99,
        "lam": 0.95,
        "clip_eps": 0.2,
        "c_vf": 0.5,
        "c_ent": 0.01,
        "ppo_epochs": 2,
        "mini_batch_size": 32,
        "hidden": 16,
    })

    large = make_agent("ppo", obs_space, act_space, agent_cfg=agent_cfg, buffer_capacity=8192)
    assert large.config.buffer_capacity == 8192

    small = make_agent("ppo", obs_space, act_space, agent_cfg=agent_cfg, buffer_capacity=512)
    assert small.config.buffer_capacity == PPOConfig.buffer_capacity

    default_cfg = make_agent("ppo", obs_space, act_space, buffer_capacity=6000)
    assert default_cfg.config.buffer_capacity == 6000


def test_defer_values_matches_eager_values_exactly():
    torch.manual_seed(123)
    obs_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
    act_space = gym.spaces.Discrete(3)
    eager = PPOAgent(obs_space, act_space, PPOConfig(hidden_size=16, update_epochs=2, defer_values=False))
    deferred = PPOAgent(obs_space, act_space, PPOConfig(hidden_size=16, update_epochs=2, defer_values=True))
    deferred.model.load_state_dict(copy.deepcopy(eager.model.state_dict()))

    rng = np.random.default_rng(7)
    for step in range(12):
        obs = rng.standard_normal(4).astype(np.float32)
        torch.manual_seed(100 + step)
        a_e = eager.act({"a0": obs})["a0"]
        torch.manual_seed(100 + step)
        a_d = deferred.act({"a0": obs})["a0"]
        assert a_e["action"] == a_d["action"]
        reward = float(rng.normal())
        term = step == 5
        cut_obs = rng.standard_normal(4).astype(np.float32) if term else None
        eager.store_transition("a0", obs, a_e["action"], reward, a_e["val"], a_e["logp"], term, cut_obs)
        deferred.store_transition("a0", obs, a_d["action"], reward, a_d["val"], a_d["logp"], term, cut_obs)

    loss_e = eager.update(last_vals={"a0": 0.5}, generator=torch.Generator().manual_seed(99))
    loss_d = deferred.update(last_vals={"a0": 0.5}, generator=torch.Generator().manual_seed(99))
    assert loss_e["loss_policy"] == pytest.approx(loss_d["loss_policy"], abs=1e-6)
    assert loss_e["loss_value"] == pytest.approx(loss_d["loss_value"], abs=1e-6)
    for p_e, p_d in zip(eager.model.parameters(), deferred.model.parameters()):
        assert torch.allclose(p_e, p_d, atol=1e-6)
