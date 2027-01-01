from types import SimpleNamespace

import numpy as np
import torch

from agents.ppo import RolloutBuffer
from core_marl.mediator import CoffeeShopMediator
from core_marl.memory import PrioritizedBuffer, ScoredMemory, Transition


def make(agent, reward, env=0):
    z = torch.zeros(4)
    return Transition(agent, env, z, z, z, torch.tensor(0), torch.tensor(0.0),
                      reward, 0.0, 0.0, False)


def test_old_memories_expire_only_with_max_age():
    for max_age, kept in ((None, 1), (2000, 0)):
        buf = PrioritizedBuffer(100, max_age=max_age)
        first = SimpleNamespace(priority=1e9)
        buf.push(first)
        for _ in range(5000):
            buf.push(SimpleNamespace(priority=1.0))
        assert sum(m is first for m in buf) == kept


def test_each_transition_is_pushed_once():
    buf, z = RolloutBuffer(), torch.zeros(4)
    sizes = []
    for _ in range(2):
        for _ in range(3):
            buf.record_action(0, z, z, torch.tensor(0), torch.tensor(0.0), 0.0)
            buf.record_outcome(z, 0.0, 0.0, False, False)
        sizes.append(len(buf.new_transitions("a")))
    assert sizes == [3, 3]
    buf.clear()
    assert buf.new_transitions("a") == []


def test_fixed_broadcast_varies():
    distinct = {}
    for fixes in (False, True):
        m = CoffeeShopMediator(global_obs_dim=4, critic_hidden=8, sharing_fixes=fixes)
        m._rng = np.random.default_rng(0)
        for i in range(200):
            t = make("env0_agent_1", 1.0)
            m._buffer.push(ScoredMemory(t, 1.0, 0.0, 1.0 + i / 1000))
        distinct[fixes] = len({id(x) for _ in range(50) for x in m.broadcast("env0_agent_0", 1.0)})
    assert distinct[False] == 16 and distinct[True] > 100


def test_gate_follows_critic():
    torch.manual_seed(0)
    m = CoffeeShopMediator(global_obs_dim=4, critic_hidden=32, gamma=0.0, sharing_fixes=True)
    batch = []
    for i in range(64):
        t = make("a", float(i % 2))
        t.global_obs = torch.full((4,), float(i % 2))
        batch.append(ScoredMemory(t, 1.0, 0.0, 1.0))
    for _ in range(300):
        m.update_critic(batch)
    assert m.relative_critic_loss < 0.1
