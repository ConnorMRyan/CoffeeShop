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


def test_image_network_matches_between_uint8_hwc_and_float_chw():
    net = ActorCritic(3 * 64 * 64, 17, 32, image_shape=(3, 64, 64))
    raw = torch.randint(0, 256, (4, 64, 64, 3), dtype=torch.uint8)
    flat = (raw.permute(0, 3, 1, 2).to(torch.float32) / 255.0).reshape(4, -1)
    dist_hwc, val_hwc = net(raw)
    dist_chw, val_chw = net(flat)
    torch.testing.assert_close(dist_hwc.probs, dist_chw.probs)
    torch.testing.assert_close(val_hwc, val_chw)
    single_dist, single_val = net(raw[1])
    torch.testing.assert_close(single_dist.probs, dist_chw.probs[1])
    torch.testing.assert_close(single_val, val_chw[1])


def test_rate_experience_reuses_next_obs_and_matches_critic_update():
    from envs.needle import NeedleWrapper
    env = NeedleWrapper()
    rng = np.random.default_rng(1)
    obs = rng.random((21, env.obs_dim), dtype=np.float32)
    # Chain obs[t] -> obs[t+1] identically, matching scripts/train.py
    batch = ExperienceBatch(
        [{"agent_0": obs[t]} for t in range(20)],
        [{"agent_0": 0}] * 20,
        [{"agent_0": float(rng.random())} for _ in range(20)],
        [{"agent_0": t == 10} for t in range(20)],
        [{"agent_0": False}] * 20,
        [{"agent_0": obs[t + 1]} for t in range(20)],
        [{}] * 20,
    )
    m1 = CoffeeShopMediator(env)
    m2 = CoffeeShopMediator(env)
    m2.critic.load_state_dict(m1.critic.state_dict())
    _, loss_rate = m1.rate_experience(batch)[2:]
    _, loss_eval = m2.evaluate_and_prioritize(batch)
    assert loss_rate == pytest.approx(loss_eval, rel=1e-5)
    for a, b in zip(m1.critic.parameters(), m2.critic.parameters()):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_shared_buffer_can_drop_next_obs_and_prepare_sampling():
    from core_marl.experience_buffer import SharedExperienceBuffer
    obs = torch.randint(0, 256, (64, 64, 3), dtype=torch.uint8)
    batch = ExperienceBatch(
        [{"a": obs}, {"a": obs}], [{"a": 1}, {"a": 2}], [{"a": 0.0}, {"a": 0.0}],
        [{"a": False}, {"a": False}], [{"a": False}, {"a": False}],
        [{"a": obs}, {"a": obs}], [{}, {}],
    )
    buf = SharedExperienceBuffer(capacity=10, keep_next_obs=False)
    buf.add([1.0, 3.0], timestamp=0, batch=batch, outcomes=[1.0, 2.0])
    assert all(m.data[5] == {} for m in buf._storage)
    prepared = buf.prepare_sample(min_outcome=1.5, source="a")
    assert prepared is not None
    picked = buf.sample_prepared(prepared, n=5)
    assert all(a["a"] == 2 for a in picked.actions)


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


def _agents(n, **config):
    import gymnasium as gym

    from agents.ppo import PPOAgent, PPOConfig
    agents = {}
    for i in range(n):
        torch.manual_seed(i)
        agents[f"a{i}"] = PPOAgent(gym.spaces.Box(0, 1, (6,)), gym.spaces.Discrete(3), PPOConfig(minibatch_size=16, **config))
    return agents


def _play(agents, steps=60):
    rng = np.random.default_rng(0)
    obs = rng.random((steps + 1, 6), dtype=np.float32)
    for aid, agent in agents.items():
        torch.manual_seed(7)
        for t in range(steps):
            act = agent.act({aid: obs[t]})[aid]
            agent.store_transition(aid, obs[t], act["action"], float(rng.random()), act["val"], act["logp"], t % 20 == 19)
    return obs[steps]


def _weights(agent):
    return torch.cat([p.detach().flatten().cpu() for p in agent.model.parameters()])


def test_working_out_values_later_changes_nothing():
    results = []
    for defer in (False, True):
        agents = _agents(1, defer_values=defer)
        _play(agents)
        torch.manual_seed(3)
        agents["a0"].update(last_vals={"a0": 0.5})
        results.append(_weights(agents["a0"]))
    torch.testing.assert_close(*results, atol=1e-5, rtol=1e-4)


def test_updating_together_matches_one_at_a_time():
    from agents.ppo import update_together
    results = []
    threads = torch.get_num_threads()
    try:
        for count in (1, 4):  # one thread means one agent after the other
            agents = _agents(3, defer_values=True)
            last = _play(agents)
            torch.manual_seed(3)
            torch.set_num_threads(count)
            losses = update_together(agents, {aid: last for aid in agents})
            assert torch.get_num_threads() == count
            assert len(losses) == 3
            results.append(torch.cat([_weights(a) for a in agents.values()]))
    finally:
        torch.set_num_threads(threads)
    torch.testing.assert_close(*results, atol=1e-5, rtol=1e-4)


def test_playing_ahead_matches_playing_one_step_at_a_time(crafter):
    from envs.crafter.wrapper import CrafterWrapper
    from models.common import ImageNet
    actors = {a: ImageNet((3, 64, 64), 32, 17) for a in crafter.agent_ids}
    plain = CrafterWrapper(num_agents=2, length=3, seed=1, parallel=False)
    obs, _ = crafter.reset()
    plain.reset()
    for _ in range(2):  # the second stretch starts partway through an episode
        crafter.play_ahead(actors, 4)
        for _ in range(4):
            planned = crafter.planned_actions()
            for a, info in planned.items():
                expected = actors[a](obs[a]).log_softmax(-1)[info["action"]].item()
                assert info["logp"] == pytest.approx(expected, abs=1e-5)
            actions = {a: info["action"] for a, info in planned.items()}
            got, want = crafter.step(actions), plain.step(actions)
            assert got[1:] == want[1:]
            obs = got[0]
            for a in crafter.agent_ids:
                assert torch.equal(obs[a], want[0][a])
                if got[2][a] or got[3][a]:
                    obs[a] = crafter.reset_agent(a)
                    assert torch.equal(obs[a], plain.reset_agent(a))
    assert crafter.planned_actions() == {}


def test_faster_drawing_gives_the_same_pixels():
    crafter = pytest.importorskip("crafter")
    from crafter import engine, objects

    from envs.crafter.fast_view import FastLocalView
    env = crafter.Env(seed=4)
    env.reset()
    world, player, unit = env._world, env._player, np.array([7, 7])
    original = engine.LocalView(world, env._textures, env._local_view._grid)
    faster = FastLocalView(original)
    rng = np.random.default_rng(0)
    free = [(x, y) for x in range(64) for y in range(64) if world[x, y][1] is None]
    for i in rng.choice(len(free), 400, replace=False):
        kind = [objects.Cow, objects.Plant][i % 2]
        world.add(kind(world, free[i]))
    drawn = 0
    spots = [(0, 0), (63, 63), (0, 40), (31, 63), *rng.integers(0, 64, (60, 2))]
    for i, pos in enumerate(spots):  # corners and edges too, by day and night, awake and asleep
        if world[pos][1] is not None:
            continue
        world.move(player, pos)
        world.daylight, player.sleeping = [1.0, 0.6, 0.1][i % 3], i % 5 == 0
        images = []
        drawn += 1
        for view in (original, faster):
            world.random = np.random.RandomState(i)  # the night adds noise
            images.append(view(player, unit))
        np.testing.assert_array_equal(*images)
        assert images[0].dtype == images[1].dtype
    assert drawn > 30
