"""When agents meet, and what PPO makes of episodes that are cut short."""
import numpy as np
import pytest
import torch

from agents.ppo import PPOAgent, PPOConfig, RolloutBuffer
from scripts.train import meeting_after


def _meetings(until, resume_step=0, **schedule):
    step, steps = resume_step, []
    while (step := meeting_after(step, resume_step, **schedule)) <= until:
        steps.append(step)
    return steps


def test_gaps_between_meetings_grow_steadily():
    meetings = _meetings(300_000, start=1000, end=5000, warmup=200_000)
    gaps = np.diff([0, *meetings])
    assert gaps[0] == 1000 and gaps[-1] == 5000
    assert (np.diff(gaps) >= 0).all() and gaps.max() == 5000
    # A resumed run starts again with frequent meetings, to fill its empty buffers
    resumed = _meetings(350_000, resume_step=50_000, start=1000, end=5000, warmup=200_000)
    assert [m - 50_000 for m in resumed] == meetings


def test_without_a_warmup_meetings_fall_on_multiples_of_the_interval():
    assert _meetings(1000, start=256, end=5000, warmup=0) == [256, 512, 768]
    assert _meetings(1000, resume_step=300, start=256, end=5000, warmup=0) == [512, 768]


def test_an_episode_cut_short_still_counts_what_came_next():
    buf = RolloutBuffer(capacity=8, obs_shape=(1,))
    # Three episodes of two steps with reward 1: cut short, really over, and still going at the end
    for step in range(6):
        buf.store([0.0], 0, 1.0, 0.0, 0.0, terminal=step in (1, 3), cut_obs=[9.0] if step == 1 else None)
    assert buf.cut_obs == {1: [9.0]}
    got = buf.get(gamma=0.5, lam=1.0, last_val=8.0, cut_vals={1: 4.0})
    assert got["ret"].tolist() == [1 + 0.5 * 3, 1 + 0.5 * 4, 1 + 0.5 * 1, 1, 1 + 0.5 * 5, 1 + 0.5 * 8]
    assert not buf.cut_obs


@pytest.mark.parametrize("defer", [False, True])
def test_the_agent_asks_its_critic_what_a_cut_episode_was_worth(defer):
    import gymnasium as gym
    agent = PPOAgent(gym.spaces.Box(0, 1, (3,)), gym.spaces.Discrete(2), PPOConfig(defer_values=defer))
    after = {2: np.array([0.0, 1, 0], np.float32), 4: torch.tensor([0.0, 0, 1])}  # worlds return either kind
    for step in range(6):
        act = agent.act({"a": np.ones(3, np.float32)})["a"]
        agent.store_transition("a", np.ones(3, np.float32), act["action"], 0.0, act["val"], act["logp"],
                               step in after, after.get(step))
    worth = agent._cut_values(agent.buffers["a"])
    for step, obs in after.items():
        assert worth[step] == pytest.approx(agent.model.critic(torch.as_tensor(obs)).item(), abs=1e-6)
    agent.update(last_vals={"a": 0.0})
    assert not agent.buffers["a"].cut_obs
