from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch

from agents.ppo import ActorCritic, PPOAgent, PPOConfig
from core_marl.mediator import CentralCriticNetwork
from core_marl.social_actor import SocialActor, SocialActorConfig
from models.entity import BlockSpec, EntityEncoder, EntityLayout
from scripts.train import entity_layout


def layout():
    # Synthetic layout, not an Isaac ABI dependency: 2 ordered globals,
    # two three-feature entities, one two-feature entity, 1 ordered global.
    return EntityLayout(
        "synthetic-v1", 11,
        (BlockSpec("player", 0, 1, ("x", "y")), BlockSpec("map", 10, 1, ("visited",))),
        (BlockSpec("object", 2, 2, ("present", "x", "y")), BlockSpec("other", 8, 1, ("present", "size"))),
    )


def obs():
    return torch.tensor([0.1, 0.2, 1., 0.3, 0.4, 1., -0.5, 0.6, 1., 0.7, 1.])


def test_entity_pool_numpy_formula_shapes_slot_invariance_and_absence():
    net = EntityEncoder(layout(), 3)
    x = obs()
    actual = net(x)
    # The ordered inputs stay ordered; only entity rows are pooled.
    a = x.numpy()
    parts = [a[:2], a[-1:]]
    for b in layout().entities:
        proj = net.projections[b.name]
        rows = a[b.offset:b.offset+b.size].reshape(b.rows, -1)
        present = rows[:, :1] != 0
        expected = np.where(present, np.tanh(np.where(present, rows, 0) @ proj.weight.detach().numpy().T
                                             + proj.bias.detach().numpy()), 0).sum(0)
        parts.append(expected)
    np.testing.assert_allclose(actual.detach().numpy(), np.concatenate(parts), rtol=1e-6, atol=1e-6)
    shuffled = x.clone()
    shuffled[2:8] = x[2:8].reshape(2, 3).flip(0).flatten()
    torch.testing.assert_close(net(shuffled), actual)
    assert net(x.reshape(1, 1, -1).expand(2, 3, 11)).shape == (2, 3, 9)
    hidden = x.clone()
    hidden[5:8] = torch.tensor([0., 1e30, -1e30])
    hidden[8:10] = torch.tensor([0., float("nan")])
    zeroed = hidden.clone()
    zeroed[5:10] = 0
    hidden.requires_grad_()
    out = net(hidden)
    torch.testing.assert_close(out, net(zeroed))
    out.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert hidden.grad[5:10].abs().sum() == 0
    assert all(torch.isfinite(param.grad).all() for param in net.parameters())
    with pytest.raises(ValueError, match="does not match"):
        net(x[:-1])


def test_layout_checkpoint_rejects_same_shape_different_schema(tmp_path):
    spec = layout()
    model = ActorCritic(11, 4, 8, entity_layout=spec)
    torch.save(model.state_dict(), tmp_path / "model.pt")
    state = torch.load(tmp_path / "model.pt", weights_only=True)
    same = ActorCritic(11, 4, 8, entity_layout=spec)
    same.load_state_dict(state)
    torch.testing.assert_close(model.actor(obs()), same.actor(obs()))
    changed = ActorCritic(11, 4, 8, entity_layout=replace(spec, schema="different-v1"))
    with pytest.raises(RuntimeError, match="layout or entity width mismatch"):
        changed.load_state_dict(state)
    with pytest.raises(RuntimeError):
        ActorCritic(11, 4, 8).load_state_dict(state)
    flat = ActorCritic(11, 4, 8)
    assert list(flat.actor.state_dict()) == ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
    with pytest.raises(ValueError, match="matching flat observation"):
        ActorCritic(12, 4, 8, entity_layout=spec)
    with pytest.raises(ValueError, match="between"):
        EntityEncoder(spec, 0)


def test_actor_critic_ppo_and_bc_and_mediator_gradients():
    spec = layout()
    agent = PPOAgent(gym.spaces.Box(-np.inf, np.inf, (11,), np.float32),
                     gym.spaces.Discrete(4),
                     PPOConfig(hidden_size=8, entity_layout=spec, entity_width=3,
                               buffer_capacity=8, update_epochs=1, minibatch_size=4, defer_values=True))
    device = agent.device
    x = obs().numpy()
    before = agent.model.actor.encoder.projections["object"].weight.detach().clone()
    for i in range(4):
        a = agent.act({"a": x})["a"]
        agent.store_transition("a", x, a["action"], float(i), a["val"], a["logp"], i == 3)
    losses = agent.update(last_vals={"a": 0.0})
    assert all(np.isfinite(v) for v in losses.values())
    assert not torch.equal(before, agent.model.actor.encoder.projections["object"].weight)
    bc_before = agent.model.actor.encoder.projections["object"].weight.detach().clone()
    critic_before = agent.model.critic.encoder.projections["object"].weight.detach().clone()
    actor = SocialActor(agent, SocialActorConfig(id="a", omega_init=0.2, omega_learnable=False))
    loss = actor.imitate(torch.tensor(x, device=device).repeat(4, 1), torch.arange(4, device=device))
    assert np.isfinite(loss)
    assert not torch.equal(bc_before, agent.model.actor.encoder.projections["object"].weight)
    torch.testing.assert_close(critic_before, agent.model.critic.encoder.projections["object"].weight)
    mediator = CentralCriticNetwork(11, 8, entity_layout=spec, entity_width=3)
    mediator(obs().repeat(2, 3, 1)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mediator.parameters())
    # The encoder choice must not quietly apply to an arbitrary same-shaped environment.
    with pytest.raises(ValueError, match="requires a real Isaac"):
        entity_layout("deepsets", object())
    assert entity_layout("auto", object()) is None


def test_installed_isaac_encoder_matches_numpy_reference():
    pool = pytest.importorskip("isaac_rl.entity_pool")
    from models.entity import isaac_v1_layout

    spec = isaac_v1_layout()
    net = EntityEncoder(spec, 16)
    assert spec.obs_dim == 800 and net.output_dim == 464
    rng = np.random.default_rng(31)
    batch = rng.standard_normal((3, 2, spec.obs_dim)).astype(np.float32)
    for b in spec.entities:
        block = batch[..., b.offset:b.offset+b.size].reshape(3, 2, b.rows, len(b.fields))
        block[..., 0] = rng.integers(0, 2, block.shape[:-1])
    layers = {k: {"w": v.weight.detach().numpy().T, "b": v.bias.detach().numpy()}
              for k, v in net.projections.items()}
    ref = pool.pooled_features(batch, layers, np)
    np.testing.assert_allclose(net(torch.from_numpy(batch)).detach().numpy(), ref, atol=2e-6, rtol=2e-6)
    deep = ActorCritic(800, 45, 128, entity_layout=spec, entity_width=16)
    flat = ActorCritic(800, 45, 88)
    n = lambda model: sum(p.numel() for p in model.parameters())
    assert (n(deep.actor), n(flat.actor), n(deep.critic), n(flat.critic)) == (82461, 82325, 76785, 78409)
