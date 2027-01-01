"""Fast checks of the sharing path: buffer, decay, and the imitation step.

Checks marked ``known_gap`` describe what sharing should do but doesn't yet. They
are strict, so the suite fails as soon as one is fixed and its mark can come off.
"""
import numpy as np
import pytest
import torch

from agents.ppo import PPOAgent
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig
from core_marl.experience_buffer import ExperienceBatch
from core_marl.mediator import MediatorConfig
from envs.needle.wrapper import PATH_ACTIONS, NeedleWrapper
from experiments.sharing_checks import add_row, run


def known_gap(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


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


@known_gap("eviction ignores age, so a full buffer of stale surprises rejects fresh experience")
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
    actor.incorporate_shared_experience(obs, act).backward()
    grad = sum(p.grad.norm().item() ** 2 for p in agent.model.actor.parameters()) ** 0.5
    agent.optimizer.step()
    new = agent.model(obs)[0].probs.detach()
    assert (new[:, 3] >= old[:, 3]).all()
    return grad, (old * (old / new).log()).sum(-1).mean().item()


def test_small_openness_step_is_bounded():
    _, kl = _imitate(0.05)
    assert 0 < kl < 0.01


def test_gradient_scales_with_openness():
    assert _imitate(1.0)[0] / _imitate(0.05)[0] == pytest.approx(20, rel=0.01)


def test_zero_openness_changes_nothing_on_a_new_agent():
    assert _imitate(0.0) == (0.0, pytest.approx(0.0, abs=1e-9))


@known_gap("Adam rescales every gradient, so openness 0.05 and 1.0 move a new agent equally far")
def test_policy_moves_further_when_openness_is_higher():
    assert _imitate(1.0)[1] > 5 * _imitate(0.05)[1]


@known_gap("the learned openness only ever gets a push downwards, whatever is shared")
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


@known_gap("only the step that earned the reward is surprising, so the way there is never shared")
def test_most_of_a_winning_path_gets_shared():
    torch.manual_seed(0)
    env = NeedleWrapper(n_agents=1)
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
    shared = SharedExperienceBuffer(capacity=5000)
    obs, _ = env.reset()
    for meeting in range(1, 41):
        batch = ExperienceBatch()
        for _ in range(256):
            act = {"agent_0": env.expert_action("agent_0")}
            nxt, rew, term, _, _ = env.step(act)
            add_row(batch, obs, act, rew, term, dict(nxt))
            obs = {"agent_0": env.reset_agent("agent_0")} if term["agent_0"] else nxt
        td, _ = mediator.evaluate_and_prioritize(batch)
        shared.add(td.tolist(), meeting * 256, batch)
    top = shared.sample_top(meeting * 256, 32).observations
    assert len({int(o["agent_0"].argmax()) for o in top}) > len(PATH_ACTIONS) / 2


def test_shared_steps_reach_blind_agents_when_the_whole_path_is_sampled():
    """Same buffer and imitation step, but picking shared steps at random."""
    closed = run("oracle", "random", omega=0.0, seed=0, steps=3072, clone_steps=16)
    opened = run("oracle", "random", omega=0.8, seed=0, steps=3072, clone_steps=16)
    assert closed["curve"][-1]["reach"] < 0.001
    assert opened["curve"][-1]["reach"] > 0.5
    assert opened["finite"]
    assert opened["curve"][-1]["loss"] < opened["curve"][0]["loss"]
