import numpy as np
import pytest
import torch

from agents.ppo import PPOAgent
from core_marl.judge import Judge, how_it_went
from core_marl.mediator import CoffeeShopMediator


def steps(n, rng, side=None):
    """Situations on a line from -1 to 1. Move 1 goes well on the right, move 0 on the left."""
    obs = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
    if side is not None:
        obs[:, 0] = side * np.abs(obs[:, 0])
    actions = rng.integers(2, size=n)
    return torch.as_tensor(obs), torch.as_tensor(actions), np.where((obs[:, 0] > 0) == (actions == 1), 1.0, -1.0)


def test_ranks_ignore_reward_size_and_average_one_half():
    x = np.array([3.0, -1.0, 3.0, 0.0, 10.0])
    assert np.allclose(how_it_went(x), how_it_went(20 * x + 7))
    assert np.allclose(how_it_went(x), [0.625, 0, 0.625, 0.25, 1])
    assert how_it_went(x).mean() == pytest.approx(0.5)
    assert np.allclose(how_it_went(np.zeros(4)), 0.5)


def test_judges_similar_situations_it_has_never_met():
    torch.manual_seed(0)
    rng, judge = np.random.default_rng(0), Judge(4, 2, seed=0)
    for _ in range(20):
        judge.learn(*steps(512, rng))
    obs, actions, went = steps(1000, rng)
    weights = judge.weigh(obs, actions)
    clear = np.abs(obs[:, 0].numpy()) > 0.2
    assert weights[clear & (went > 0)].min() > 1.2 and weights[clear & (went < 0)].max() < 0.8
    assert weights.min() >= 0 and weights.max() <= 4


def test_stays_unsure_where_it_has_no_experience():
    torch.manual_seed(0)
    rng, judge = np.random.default_rng(0), Judge(4, 2, seed=0)
    elsewhere = steps(2000, rng, side=-1)
    for _ in range(20):
        judge.learn(*steps(512, rng, side=1), shared=elsewhere[:2])
    far = elsewhere[0][:, 0].numpy() < -0.3
    unknown = judge.verdict(*elsewhere[:2])[far]
    assert 0.2 < np.quantile(unknown, 0.1) and np.quantile(unknown, 0.9) < 0.8
    obs, actions, went = steps(1000, rng, side=1)
    known = judge.verdict(obs, actions)
    assert known[went < 0].mean() < 0.05 and known[went > 0].mean() > 0.95


def test_judges_the_move_and_not_how_lucky_the_situation_is():
    rng, judge = np.random.default_rng(0), Judge(4, 2, seed=0)
    for _ in range(20):
        obs, actions, _ = steps(512, rng)
        judge.learn(obs, actions, obs[:, 0].numpy().astype(float))  # the move makes no difference
    obs, actions, _ = steps(1000, rng)
    assert 0.2 < np.quantile(judge.verdict(obs, actions), 0.1) and np.quantile(judge.verdict(obs, actions), 0.9) < 0.8


def test_learning_leaves_the_global_random_numbers_alone():
    rng, judge = np.random.default_rng(0), Judge(4, 2)
    torch_before, numpy_before = torch.get_rng_state(), np.random.get_state()[1].copy()
    judge.learn(*steps(64, rng), shared=steps(64, rng)[:2])
    assert torch.equal(torch_before, torch.get_rng_state())
    assert np.array_equal(numpy_before, np.random.get_state()[1])


@pytest.mark.parametrize("mode", ["learned", "shuffled"])
def test_agents_copy_what_their_judge_favors(mode):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    mediator = CoffeeShopMediator(4, sharing_fixes=True, sharing_paths=True, judge=mode, critic_hidden=8)
    mediator._rng = np.random.default_rng(1)
    agent = PPOAgent("env0_agent_0", 4, 2, 4, mediator, hidden=8)
    obs, actions, went = steps(512, rng)
    mediator.paths.add("peer", obs, actions, np.ones(512), 511)
    for _ in range(20):
        agent._to_judge = steps(512, rng)
        weights, signals = agent._ask_judge(511)
    usual = mediator.paths.chances(mediator.paths.readable(id(agent)), 511)
    ratio = weights / usual
    gap = ratio[went > 0].mean() - ratio[went < 0].mean()
    assert signals["judge_accuracy"] > 0.5 and signals["judge_moved"] > 0.1
    assert gap > 1 if mode == "learned" else abs(gap) < 0.3


def test_settings_are_checked():
    with pytest.raises(ValueError):
        CoffeeShopMediator(4, sharing_paths=True, judge="maybe", critic_hidden=8)
    with pytest.raises(ValueError):
        CoffeeShopMediator(4, judge="learned", critic_hidden=8)
