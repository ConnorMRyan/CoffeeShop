import numpy as np
import torch

from core_marl.paths import PathBuffer, worth_copying


def test_whole_way_to_a_success_gets_credit():
    zeros = np.zeros(6)
    rewards = np.array([0, 0, 0, 1.0, 0, 0])
    worth = worth_copying(rewards, zeros, zeros, zeros, 0.0, 0.9)
    assert np.allclose(worth, [0.729, 0.81, 0.9, 1.0, 0, 0])


def test_credit_stops_at_episode_end_and_disappointments_get_none():
    rewards, dones = np.array([0, 0, 1.0]), np.array([0, 1, 0])
    values = np.array([0.0, 0.0, 2.0])
    assert np.allclose(worth_copying(rewards, values, dones, np.zeros(3), 0.0, 0.9), 0)


def test_reads_only_others_and_keeps_steps_matched():
    buf, rng = PathBuffer(), np.random.default_rng(0)
    for source in (0, 1):
        ids = torch.arange(50) + 100 * source
        buf.add(source, ids[:, None].float(), ids, (np.arange(50) % 2).astype(float), end_time=49)
    obs, actions = buf.sample(0, 49, 500, rng)
    assert torch.equal(obs[:, 0].long(), actions)
    assert actions.min() >= 100 and (actions % 2 == 1).all()
    assert PathBuffer().sample(0, 0, 4, rng) is None


def test_own_only_reads_nothing_from_others():
    buf = PathBuffer(own_only=True)
    for source in (0, 1):
        ids = torch.arange(50) + 100 * source
        buf.add(source, ids[:, None].float(), ids, np.ones(50), end_time=49)
    _, actions = buf.sample(0, 49, 500, np.random.default_rng(0))
    assert actions.max() < 100
