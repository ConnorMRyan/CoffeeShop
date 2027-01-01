"""What a real Crafter run relies on: separate episodes, scoring, parallel games and the image network."""
import math

import numpy as np
import pytest
import torch

from agents.ppo import ActorCritic
from core_marl.experience_buffer import ExperienceBatch
from core_marl.mediator import CentralCriticNetwork, CoffeeShopMediator
from utils.episodes import EpisodeLog, crafter_score, read_episodes


def test_image_network_takes_one_image_or_many():
    net = ActorCritic(3 * 64 * 64, 17, 32, image_shape=(3, 64, 64))
    images = torch.rand(5, 3 * 64 * 64)
    dist, value = net(images)
    one_dist, one_value = net(images[2])
    assert dist.probs.shape == (5, 17) and value.shape == (5, 1)
    assert one_dist.probs.shape == (17,) and one_value.shape == (1,)
    torch.testing.assert_close(dist.probs[2], one_dist.probs)
    assert sum(p.numel() for p in net.parameters()) < 1_000_000


def test_critic_update_in_parts_matches_one_big_update():
    from envs.needle import NeedleWrapper
    mediator = CoffeeShopMediator(NeedleWrapper())
    dim, n = mediator.env.obs_dim, 5000
    rng = np.random.default_rng(0)
    obs, nxt = rng.random((2, n, dim), dtype=np.float32)
    rew, term = rng.random(n), rng.random(n) < 0.1
    batch = ExperienceBatch([{"agent_0": o} for o in obs], [{"agent_0": 0}] * n, [{"agent_0": r} for r in rew],
                            [{"agent_0": bool(d)} for d in term], [{"agent_0": False}] * n,
                            [{"agent_0": o} for o in nxt], [{}] * n)
    whole = CentralCriticNetwork(dim, mediator.config.hidden_size).to(mediator.device)
    whole.load_state_dict(mediator.critic.state_dict())
    optimizer = torch.optim.Adam(whole.parameters(), lr=mediator.config.learning_rate)
    to = lambda x: torch.as_tensor(x, dtype=torch.float32, device=mediator.device)  # noqa: E731
    with torch.no_grad():
        target = to(rew)[:, None] + mediator.config.gamma * whole(to(nxt)) * (1 - to(term)[:, None])
    error = whole(to(obs)) - target
    loss = (error ** 2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(whole.parameters(), 1.0)
    optimizer.step()

    errors, reported = mediator.evaluate_and_prioritize(batch)
    assert reported == pytest.approx(loss.item(), rel=1e-4)
    torch.testing.assert_close(errors, error.detach().abs().squeeze(-1))
    for a, b in zip(mediator.critic.parameters(), whole.parameters()):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-3)


def test_crafter_score_is_the_geometric_mean_of_success_rates():
    episodes = [{"achievements": ["wood", "drink"]}, {"achievements": ["wood"]}]
    expected = math.exp((math.log(101) + math.log(51) + math.log(1)) / 3) - 1
    assert crafter_score(episodes, ["wood", "drink", "diamond"]) == pytest.approx(expected)
    assert crafter_score([{"achievements": ["a", "b"]}], ["a", "b"]) == pytest.approx(100)
    assert crafter_score([], ["a"]) == 0


def test_episode_log_counts_each_agent_separately_and_drops_replayed_steps(tmp_path):
    path = tmp_path / "run" / "episodes.jsonl"
    log = EpisodeLog(path, achievements=["wood"])
    for step in range(1, 7):
        done = {"a": step % 2 == 0, "b": step == 5}
        log.add(step, {"a": 1.0, "b": 0.5}, done, {"a": {"achievements": ["wood"]}})
    rows = read_episodes(path)
    assert [(r["step"], r["agent"], r["return"], r["length"]) for r in rows] == [
        (2, "a", 2.0, 2), (4, "a", 2.0, 2), (5, "b", 2.5, 5), (6, "a", 2.0, 2)]
    resumed = EpisodeLog(path, resume_step=4, achievements=["wood"])
    assert [r["step"] for r in read_episodes(path)] == [2, 4]
    assert resumed.summary()["crafter_score"] == pytest.approx(100)


@pytest.fixture(params=[False, True], ids=["one process", "parallel"])
def crafter(request):
    pytest.importorskip("crafter")
    from envs.crafter.wrapper import CrafterWrapper
    env = CrafterWrapper(num_agents=2, length=3, seed=1, parallel=request.param)
    yield env
    env.close()


def test_one_agent_can_restart_while_the_other_plays_on(crafter):
    first, _ = crafter.reset()
    assert not torch.equal(first["agent_0"], first["agent_1"])  # different worlds
    for _ in range(2):
        *_, truncated, _ = crafter.step({"agent_0": 0})
    assert not truncated["agent_0"]
    _, _, terminated, truncated, infos = crafter.step({"agent_0": 0, "agent_1": 0})
    assert truncated == {"agent_0": True, "agent_1": False} and not any(terminated.values())
    assert "achievements" in infos["agent_0"] and "achievements" not in infos["agent_1"]
    second = crafter.reset_agent("agent_0")
    assert not torch.equal(second, first["agent_0"])
    *_, truncated, _ = crafter.step({"agent_0": 0, "agent_1": 0})
    assert not any(truncated.values())


def test_worlds_depend_only_on_the_seed(crafter):
    from envs.crafter.wrapper import CrafterWrapper
    plain = CrafterWrapper(num_agents=2, seed=1, parallel=False)
    worlds = [plain.reset()[0], *({a: plain.reset_agent(a) for a in plain.agent_ids} for _ in range(2))]
    again = [crafter.reset()[0], *({a: crafter.reset_agent(a) for a in crafter.agent_ids} for _ in range(2))]
    again_seeded, _ = crafter.reset(seed=1)
    for a in plain.agent_ids:
        assert all(torch.equal(x[a], y[a]) for x, y in zip(worlds, again))
        assert torch.equal(worlds[0][a], again_seeded[a])
