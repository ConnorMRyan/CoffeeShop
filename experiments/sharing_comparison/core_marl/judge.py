"""A judge for shared steps: each agent learns how moves like this one went for it.

Picking advice (core_marl/advice.py in the main code) only knows a situation it has met
exactly before. The judge is a small network instead, so what an agent learned in one
situation carries over to similar ones.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import torch


def how_it_went(advantages: np.ndarray) -> np.ndarray:
    """Rank a rollout's steps from 0 (went worst) to 1 (went best), with ties sharing a rank.

    Ranks do not depend on the size of the rewards, and always average one half.
    """
    values, where, counts = np.unique(advantages, return_inverse=True, return_counts=True)
    if len(values) == 1:
        return np.full(len(advantages), 0.5)
    return ((np.cumsum(counts) - (counts + 1) / 2) / (len(advantages) - 1))[where]


class Judge:
    """Predicts, from one agent's own steps, how well a move in a situation would go for it.

    It is really ``panel`` small networks, each trained on its own random part of the agent's
    steps. Each first guesses how the situation goes whatever the agent does, and then how much
    the move changes that, because some situations simply turn out better than the agent
    expected and that says nothing about the move. The verdict is how sure they are, together, that the move goes better than usual:
    near 1 if they all say so, near 0 if they all say the opposite. Single outcomes are mostly
    luck, so how sure the panel is says more than how well it expects the move to go.

    Steps shared by others are mixed into the training with the answer "the move changes
    nothing". So where the agent has no experience of its own, the verdict stays near one
    half and sharing is left as it was. ``doubt`` is the weight of those steps, and ``floor``
    the smallest difference, in ranks from 0 to 1, that the panel can be sure about.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64, lr: float = 1e-3, panel: int = 8,
                 rollouts: int = 10, steps: int = 16, batch: int = 128, doubt: float = 0.25, floor: float = 0.05,
                 seed: Optional[int] = None) -> None:
        self.steps, self.batch, self.panel, self.doubt, self.floor = steps, batch, panel, doubt, floor
        self.rng = np.random.default_rng(seed)
        draws = torch.Generator().manual_seed(int(self.rng.integers(2**31)))
        sizes = [obs_dim, hidden, hidden, act_dim + 1]  # one output per move, and one for the situation
        self.weights = [(torch.randn(panel, a, b, generator=draws) / a ** 0.5).requires_grad_()
                        for a, b in zip(sizes, sizes[1:])]
        self.biases = [torch.zeros(panel, 1, b, requires_grad=True) for b in sizes[1:]]
        self.optimizer = torch.optim.Adam([*self.weights, *self.biases], lr=lr)
        self._own: Deque[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]] = deque(maxlen=rollouts)

    def _expect(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each network's guess of how the situations go, and of what the moves add, as (panel, steps)."""
        x = obs if obs.dim() == 3 else obs.expand(self.panel, *obs.shape)
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if k < len(self.weights) - 1:
                x = torch.tanh(x)
        actions = actions.long() if actions.dim() == 2 else actions.long().expand(self.panel, -1)
        return x[..., -1], x.gather(2, actions.unsqueeze(2)).squeeze(2)

    def learn(self, obs: torch.Tensor, actions: torch.Tensor, advantages: np.ndarray,
              shared: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> float:
        """Add one of the agent's own rollouts and train on the recent ones. Returns the loss."""
        # Neighboring steps share their luck, so each network gets or misses whole stretches of 32
        n = len(advantages)
        seen = np.repeat(self.rng.random((self.panel, n // 32 + 1)) < 0.5, 32, axis=1)[:, :n]
        went = torch.as_tensor(how_it_went(advantages) - 0.5, dtype=torch.float32)
        self._own.append((obs, actions.view(-1), went, seen))
        own_obs, own_actions, went = (torch.cat(x) for x in list(zip(*self._own))[:3])
        seen = np.concatenate([x[3] for x in self._own], axis=1)
        if not seen.any(axis=1).all():
            seen = np.ones_like(seen)
        mine = [np.flatnonzero(row) for row in seen]
        total = 0.0
        for _ in range(self.steps):
            i = torch.as_tensor(np.stack([self.rng.choice(m, self.batch) for m in mine]))
            situation, move = self._expect(own_obs[i], own_actions[i])
            left = went[i] - situation
            loss = (left ** 2 + (move - left.detach()) ** 2).mean(dim=1).sum()
            if shared is not None and len(shared[0]):
                j = torch.as_tensor(self.rng.integers(len(shared[0]), size=(self.panel, self.batch)))
                _, unsure = self._expect(shared[0][j], shared[1].view(-1)[j])
                loss = loss + self.doubt * (unsure ** 2).mean(dim=1).sum()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            total += loss.item() / self.panel
        return total / self.steps

    def verdict(self, obs: torch.Tensor, actions: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            _, guesses = self._expect(obs, actions.view(-1))
            return torch.special.ndtr(guesses.mean(0) / (guesses.var(0) + self.floor ** 2).sqrt()).numpy().astype(np.float64)

    def weigh(self, obs: torch.Tensor, actions: torch.Tensor) -> np.ndarray:
        """What to multiply each shared step's chance of being copied by: 0 to 4, and 1 if unsure.

        These are the three weights of picking advice, joined by a smooth curve.
        """
        return (2 * self.verdict(obs, actions)) ** 2
