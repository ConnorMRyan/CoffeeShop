"""The baseline filter, the gossip dampener and finding the newest checkpoint."""
import math

import numpy as np
import pytest

from core_marl import CoffeeShopMediator, SharedExperienceBuffer
from core_marl.experience_buffer import ExperienceBatch
from core_marl.mediator import MediatorConfig
from envs.needle.wrapper import NeedleWrapper
from experiments.sharing_checks import add_row
from utils.checkpointing import Checkpointer


def _mediator(**config):
    config = {"gossip_dampener": True, **config}
    return CoffeeShopMediator(NeedleWrapper(n_agents=2), MediatorConfig(shared_reward=False, **config))


def _episodes(rewards, aid="agent_0", length=2, finished=True):
    """One episode per reward, paid on its last step."""
    obs, batch = {aid: np.zeros(36, dtype=np.float32)}, ExperienceBatch()
    for r in rewards:
        for i in range(length):
            end = i == length - 1
            add_row(batch, obs, {aid: 0}, {aid: r if end else 0.0}, {aid: end and finished}, obs)
    return batch


def test_agent_skips_episodes_below_its_own_average():
    m, shared = _mediator(), SharedExperienceBuffer()
    steps, _, outcomes, _ = m.rate_experience(_episodes([1.0, 3.0]))
    assert outcomes == [1, 1, 3, 3]
    assert m.baseline("agent_0") == 2
    shared.add([1.0] * 4, 0, steps, outcomes)
    picked = shared.sample(50, m.baseline("agent_0"))
    assert {next(iter(r.values())) for r in picked.rewards} == {0.0, 3.0}
    assert shared.sample(50, min_outcome=4).observations == []


def test_agent_without_finished_episodes_accepts_anything():
    assert _mediator().baseline("agent_0") == -math.inf


def test_episode_split_over_two_batches_counts_both_halves():
    m = _mediator()
    m.rate_experience(_episodes([2.0], finished=False))
    _, _, outcomes, _ = m.rate_experience(_episodes([3.0]))
    assert outcomes == [5, 5]
    assert m.baseline("agent_0") == 5


def test_dampener_follows_the_papers_threshold():
    m = _mediator(window=2)
    assert m.gossip_factor() == 1  # nothing known yet
    m.rate_experience(_episodes([10.0, 10.0]))
    assert m.gossip_factor() == 1
    m.rate_experience(_episodes([7.1, 7.1]))  # still above 70% of the best
    assert m.gossip_factor() == 1
    m.rate_experience(_episodes([3.5, 3.5]))
    assert m.gossip_factor() == pytest.approx(0.5)
    m.rate_experience(_episodes([0.0, 0.0]))
    assert m.gossip_factor() == 0.1


def test_dampener_stays_out_of_the_way_when_rewards_are_negative():
    m = _mediator(window=2)
    for reward in (-10.0, -20.0):
        m.rate_experience(_episodes([reward, reward]))
    assert m.gossip_factor() == 1


def test_defences_can_be_switched_off():
    m = _mediator(window=2, baseline_filter=False, gossip_dampener=False)
    for reward in (10.0, 0.0):
        m.rate_experience(_episodes([reward, reward]))
    assert m.baseline("agent_0") == -math.inf
    assert m.gossip_factor() == 1


def test_averages_survive_a_checkpoint():
    m, other = _mediator(window=2), _mediator(window=2)
    m.rate_experience(_episodes([10.0, 10.0]))
    m.rate_experience(_episodes([2.0, 2.0]))
    other.load_stats_state(m.stats_state())
    assert other.gossip_factor() == m.gossip_factor() < 1
    assert other.baseline("agent_0") == 2


def test_newest_checkpoint_is_the_one_with_the_most_steps(tmp_path):
    for step in (50_000, 100_000, 9_000):
        (tmp_path / f"checkpoint_{step}.pt").touch()
    (tmp_path / "checkpoint_best.pt").touch()
    assert Checkpointer(dirpath=str(tmp_path)).latest() == "checkpoint_100000.pt"
