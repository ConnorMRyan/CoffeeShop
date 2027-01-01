"""Fast checks of the sharing path: buffer, decay, and the imitation step.

The expected failure describes something sharing should do but doesn't yet. It is
strict, so the suite fails as soon as it is fixed and the mark can come off.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agents.ppo import PPOAgent, PPOConfig
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig
from core_marl.experience_buffer import ExperienceBatch
from core_marl.mediator import MediatorConfig
from envs.needle.wrapper import NeedleWrapper
from experiments.sharing_checks import add_row, run


def _batch(n, action):
    batch = ExperienceBatch()
    obs = np.zeros(4, dtype=np.float32)
    for _ in range(n):
        add_row(batch, {"a": obs}, {"a": action}, {"a": 0.0}, {"a": False}, {"a": obs})
    return batch


def _held(buf, action):
    return sum(m.data[1]["a"] == action for m in buf._storage)


def _picked(buf, now, n=10):
    return {a["a"] for a in buf.sample_top(now, n).actions}


GOOD, NOISE, FRESH = 1, 0, 2


def test_breakthrough_survives_a_flood_of_noise():
    buf = SharedExperienceBuffer(capacity=100)
    buf.add([10.0] * 10, 0, _batch(10, GOOD))
    buf.add([0.01] * 1000, 0, _batch(1000, NOISE))
    assert len(buf) == 100
    assert _held(buf, GOOD) == 10
    assert _picked(buf, now=0) == {GOOD}


def test_old_breakthrough_stops_being_picked():
    buf = SharedExperienceBuffer(capacity=100, gamma_time=0.999)
    buf.add([10.0] * 10, 0, _batch(10, GOOD))
    buf.add([1.0] * 10, 5000, _batch(10, FRESH))  # 10 * 0.999 ** 5000 = 0.07
    assert _picked(buf, now=5000) == {FRESH}


def test_fresh_experience_can_enter_a_full_buffer_of_stale_memories():
    buf = SharedExperienceBuffer(capacity=100, gamma_time=0.999)
    buf.add([10.0] * 100, 0, _batch(100, GOOD))
    buf.add([1.0] * 100, 100_000, _batch(100, FRESH))  # the old ones have decayed to about 0
    assert _held(buf, FRESH) > 0


def _imitate(omega):
    """One imitation step on a new agent. Returns (gradient size, KL from the old policy)."""
    env = NeedleWrapper()
    torch.manual_seed(0)
    agent = PPOAgent(env.obs_space, env.act_space)
    actor = SocialActor(agent, SocialActorConfig(id="a", omega_init=omega))
    obs, act = torch.eye(env.obs_dim), torch.full((env.obs_dim,), 3)
    old = agent.model(obs)[0].probs.detach()
    actor.imitate(obs, act)
    grad = sum(p.grad.norm().item() ** 2 for p in agent.model.actor.parameters()) ** 0.5
    new = agent.model(obs)[0].probs.detach()
    assert (new[:, 3] >= old[:, 3]).all()
    return grad, (old * (old / new).log()).sum(-1).mean().item()


def test_small_openness_step_is_bounded():
    _, kl = _imitate(0.05)
    assert 0 < kl < 0.01


def test_gradient_scales_with_openness():
    assert _imitate(1.0)[0] / _imitate(0.05)[0] == pytest.approx(20, rel=0.01)


def test_zero_openness_changes_nothing():
    assert _imitate(0.0) == (0.0, pytest.approx(0.0, abs=1e-9))


def test_policy_moves_further_when_openness_is_higher():
    assert _imitate(1.0)[1] > 5 * _imitate(0.05)[1]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the learned openness only ever gets a push downwards, whatever is shared")
def test_learned_openness_can_rise():
    env = NeedleWrapper()
    directions = set()
    for seed in range(20):
        torch.manual_seed(seed)
        actor = SocialActor(PPOAgent(env.obs_space, env.act_space), SocialActorConfig("a", omega_learnable=True))
        before = actor.get_omega()
        actor.incorporate_shared_experience(torch.eye(env.obs_dim), torch.randint(4, (env.obs_dim,))).backward()
        actor.optimizer.step()
        directions.add(actor.get_omega() > before)
    assert True in directions


def test_buffer_draws_in_proportion_to_priority():
    np.random.seed(0)
    buf = SharedExperienceBuffer()
    buf.add([3.0, 3.0], 0, _batch(2, GOOD))
    buf.add([1.0, 1.0], 0, _batch(2, FRESH))
    buf.add([0.0] * 50, 0, _batch(50, NOISE))
    drawn = [a["a"] for a in buf.sample(4000).actions]
    assert NOISE not in drawn
    assert drawn.count(GOOD) / len(drawn) == pytest.approx(0.75, abs=0.03)


def test_buffer_with_nothing_worth_sharing_draws_nothing():
    buf = SharedExperienceBuffer()
    buf.add([0.0] * 5, 0, _batch(5, NOISE))
    assert buf.sample(32).observations == []


def _mediator(env, value=0.0):
    """A mediator whose critic expects ``value`` everywhere."""
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False, gamma=0.9))
    for p in mediator.critic.parameters():
        torch.nn.init.zeros_(p)
    torch.nn.init.constant_(mediator.critic.net[-1].bias, value)
    return mediator


def test_whole_way_to_a_success_is_rated_and_failures_are_not():
    env = NeedleWrapper(n_agents=2)
    obs, batch = np.zeros(env.obs_dim, dtype=np.float32), ExperienceBatch()
    both = {"agent_0": obs, "agent_1": obs}
    for t in range(3):  # agent_0 wins at the last step; agent_1 fails there
        end = t == 2
        add_row(batch, both, {"agent_0": 1, "agent_1": 2}, {"agent_0": float(end), "agent_1": 0.0},
                {"agent_0": end, "agent_1": end}, both)
    steps, ratings, _, _ = _mediator(env, value=0.5).rate_experience(batch)
    rated = [(list(a.items())[0], r) for a, r in zip(steps.actions, ratings)]
    assert [r for (aid, _), r in rated if aid == "agent_0"] == pytest.approx([0.31, 0.4, 0.5])
    assert [r for (aid, _), r in rated if aid == "agent_1"] == [0, 0, 0]
    assert all(len(row) == 1 for row in steps.observations)


def test_time_limit_falls_back_on_the_critic():
    env = NeedleWrapper(n_agents=1)
    obs, batch = {"agent_0": np.zeros(env.obs_dim, dtype=np.float32)}, ExperienceBatch()
    add_row(batch, obs, {"agent_0": 1}, {"agent_0": 1.0}, {"agent_0": False}, obs)
    batch.truncated[0]["agent_0"] = True
    _, ratings, _, _ = _mediator(env, value=0.5).rate_experience(batch)
    assert ratings == pytest.approx([1 + 0.9 * 0.5 - 0.5])


def test_blind_agents_learn_from_everyones_shared_steps():
    closed = run("all", "better", omega=0.0, seed=0, steps=3072, clone_steps=24)
    opened = run("all", "better", omega=0.8, seed=0, steps=3072, clone_steps=24)
    assert closed["curve"][-1]["reach"] < 0.001
    assert opened["curve"][-1]["reach"] > 0.5
    assert opened["curve"][-1]["good_moves"] > 0.9
    assert opened["finite"]


def test_default_openness_learns_the_maze_in_the_normal_training_length():
    """The defaults in conf/ must be strong enough to learn from (see results/openness.md)."""
    root = Path(__file__).resolve().parents[1] / "conf"
    openness = OmegaConf.load(root / "config.yaml").run.openness
    bc_lr = float(OmegaConf.load(root / "agent" / "ppo.yaml").bc_lr)
    assert bc_lr == PPOConfig.bc_lr
    done = run("all", "better", omega=openness, seed=0, steps=7168, clone_steps=8, bc_lr=bc_lr)
    assert done["curve"][-1]["reach"] > 0.5
