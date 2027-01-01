from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from envs import SocialEnvWrapper
from core_marl.experience_buffer import ExperienceBatch
from models.common import ImageNet


def _stack_obs(obs_list: List[Any], device: torch.device) -> torch.Tensor:
    """Stack observations without widening uint8 images before the CNN sees them."""
    if isinstance(obs_list[0], torch.Tensor):
        t = torch.stack(obs_list)
    else:
        t = torch.as_tensor(np.stack(obs_list))
    if t.dtype != torch.uint8 and t.dtype != torch.float32:
        t = t.to(torch.float32)
    return t.to(device)


@dataclass
class MediatorConfig:
    """Configuration for the CoffeeShop CoffeeShopMediator."""
    shared_reward: bool = True
    hidden_size: int = 64
    gamma: float = 0.99
    learning_rate: float = 1e-3
    baseline_filter: bool = True   # agents skip shared episodes that did worse than their own average
    # Everyone copies less while the population is doing badly. Off by default: it
    # also slows honest recovery (see results/poison_test.md).
    gossip_dampener: bool = False
    window: int = 100              # episodes per agent in the rolling averages
    gossip_threshold: float = 0.7  # "badly" means below this share of the best average so far
    gossip_floor: float = 0.1      # the dampener never goes below this
    image_shape: Tuple[int, int, int] | None = None  # (channels, height, width): read observations as images


class CentralCriticNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_size: int, image_shape: Tuple[int, int, int] | None = None):
        super().__init__()
        if image_shape is not None:
            self.net = ImageNet(image_shape, hidden_size, 1)
            return
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class CoffeeShopMediator:
    """Coordinates multi-agent interaction between env and agents.

    Now includes a centralized off-policy critic that evaluates shared
    experiences using TD-error.
    """

    def __init__(self, env: SocialEnvWrapper, config: MediatorConfig | None = None) -> None:
        self.env = env
        self.config = config or MediatorConfig()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.raw_rewards: Dict[str, float] = {}

        # We assume local observation spaces apply to central critic for now
        if hasattr(self.env, "obs_dim"):
            obs_dim = self.env.obs_dim
        elif hasattr(self.env, "obs_space") and hasattr(self.env.obs_space, "shape") and self.env.obs_space.shape is not None:
            obs_dim = int(np.prod(self.env.obs_space.shape))
        else:
            obs_dim = 96 # default overcooked

        self.critic = CentralCriticNetwork(obs_dim, self.config.hidden_size, self.config.image_shape).to(self.device)
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.learning_rate, fused=True)

        # Episode rewards, kept up to date by rate_experience
        self._recent: Dict[str, deque] = {}
        self._running: Dict[str, float] = {}
        self._best = -math.inf

    def baseline(self, aid: str) -> float:
        """The least an episode must have earned for this agent to copy from it."""
        done = self._recent.get(aid)
        if not self.config.baseline_filter or not done:
            return -math.inf
        return sum(done) / len(done)

    def averages(self) -> Dict[str, float]:
        """Every agent's average episode reward, as reported."""
        return {a: sum(d) / len(d) for a, d in self._recent.items() if d}

    def _population_average(self) -> float | None:
        means = list(self.averages().values())
        return sum(means) / len(means) if means else None

    def gossip_factor(self) -> float:
        """What to multiply openness by: 1 normally, less after a slump.

        The slump is measured against the best population average so far. A share of
        a best that isn't above zero means nothing, so there is no dampening then.
        """
        now = self._population_average()
        if not self.config.gossip_dampener or now is None or self._best <= 0:
            return 1.0
        return min(1.0, max(self.config.gossip_floor, now / (self.config.gossip_threshold * self._best)))

    def stats_state(self) -> Dict[str, Any]:
        return {"recent": {a: list(d) for a, d in self._recent.items()}, "running": dict(self._running),
                "best": self._best}

    def load_stats_state(self, state: Dict[str, Any]) -> None:
        self._recent = {a: deque(d, maxlen=self.config.window) for a, d in state["recent"].items()}
        self._running, self._best = dict(state["running"]), state["best"]

    @property
    def agent_ids(self) -> List[str]:
        return self.env.agent_ids

    def reset(self, seed: int | None = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self.env.reset(seed=seed)

    def step(
            self, actions: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        obs, rewards, terminated, truncated, infos = self.env.step(actions)

        # CRITICAL FIX 1: Capture raw rewards before any averaging
        self.raw_rewards = rewards.copy()

        # Inject raw rewards into the infos dict so the buffer can natively store them
        for aid in self.agent_ids:
            if aid not in infos:
                infos[aid] = {}
            infos[aid]["raw_reward"] = self.raw_rewards.get(aid, 0.0)

        if self.config.shared_reward:
            # average reward across agents
            if len(rewards) > 0:
                avg = sum(rewards.values()) / len(rewards)
                rewards = {aid: float(avg) for aid in rewards}

        return obs, rewards, terminated, truncated, infos

    def _predict_values(self, obs_list: List[Any], chunk: int = 2048) -> torch.Tensor:
        """Evaluate the critic on ``obs_list`` in chunks, with gradients disabled."""
        if not obs_list:
            return torch.empty(0, device=self.device)
        preds = []
        with torch.no_grad():
            for i in range(0, len(obs_list), chunk):
                obs_t = _stack_obs(obs_list[i:i + chunk], self.device)
                preds.append(self.critic(obs_t).squeeze(-1))
        return torch.cat(preds)

    def _update_critic(self, all_obs: List[Any], all_rewards: List[float], all_dones: List[float],
                       next_v: torch.Tensor, chunk: int = 2048) -> Tuple[torch.Tensor, float]:
        """One gradient update over ``all_obs``, reusing precomputed ``next_v`` targets."""
        n = len(all_obs)
        if n == 0:
            return torch.tensor([], device=self.device), 0.0

        rew_t = torch.as_tensor(all_rewards, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(all_dones, dtype=torch.float32, device=self.device)
        targets = rew_t + self.config.gamma * next_v * (1 - done_t)

        # One update on the whole batch, added up in parts so that images fit in memory
        self.optimizer.zero_grad()
        td_errors, loss = [], 0.0
        for i in range(0, n, chunk):
            part = slice(i, i + chunk)
            obs_t = _stack_obs(all_obs[part], self.device)
            current_v = self.critic(obs_t).squeeze(-1)
            target = targets[part]
            td_errors.append(torch.abs(target - current_v).detach())
            part_loss = nn.functional.mse_loss(current_v, target, reduction="sum") / n
            part_loss.backward()
            loss += part_loss.item()
        # Add gradient clipping to prevent explosion in diverse multi-agent scenarios
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.optimizer.step()

        return torch.cat(td_errors), loss

    def evaluate_and_prioritize(self, batch: ExperienceBatch) -> Tuple[torch.Tensor, float]:
        """Compute TD-error for a batch of shared experiences, update critic, return priorities."""
        all_obs, all_next_obs, all_rewards, all_dones = [], [], [], []

        for t in range(len(batch.observations)):
            for aid in self.agent_ids:
                if aid in batch.observations[t]:
                    all_obs.append(batch.observations[t][aid])
                    all_next_obs.append(batch.next_observations[t].get(aid, batch.observations[t][aid]))

                    # CRITICAL FIX 2: Extract the raw environment reward, fallback to batch.rewards if missing
                    raw_rew = batch.infos[t].get(aid, {}).get("raw_reward", batch.rewards[t].get(aid, 0.0))
                    all_rewards.append(raw_rew)

                    # CRITICAL FIX 3: Strict mathematical distinction between termination and truncation
                    is_term = batch.terminated[t].get(aid, False)
                    is_trunc = hasattr(batch, 'truncated') and batch.truncated[t].get(aid, False)

                    don = 1.0 if (is_term and not is_trunc) else 0.0
                    all_dones.append(don)

        if len(all_obs) == 0:
            return torch.tensor([], device=self.device), 0.0

        next_v = self._predict_values(all_next_obs)
        return self._update_critic(all_obs, all_rewards, all_dones, next_v)

    def rate_experience(self, batch: ExperienceBatch) -> Tuple[ExperienceBatch, List[float], List[float], float]:
        """Split a batch into single-agent steps and rate how much each is worth copying.

        A step's rating is how much better things went from there on than the
        critic expected: ``max(0, return - V(obs))``. The whole way to a success
        gets credit, and steps that led to a letdown get none. The return stops at
        the end of the agent's episode, or falls back on the critic's estimate
        where the batch or a time limit cuts the episode short.

        Each step also carries its outcome: what its whole episode earned. An episode
        still running at the end of the batch counts what it has earned so far plus
        the critic's estimate of the rest.

        Also updates the rolling averages and trains the critic.
        Returns (steps, ratings, outcomes, critic loss).
        """
        steps, ratings, outcomes = ExperienceBatch(), [], []
        all_obs, all_next_obs, all_rewards, all_dones = [], [], [], []
        agent_slices: List[Tuple[str, List[int], List[float], int, int]] = []

        for aid in self.agent_ids:
            times = [t for t, obs in enumerate(batch.observations) if aid in obs]
            if not times:
                continue
            start = len(all_obs)
            earned: List[float] = []
            for t in times:
                obs_item = batch.observations[t][aid]
                nxt_item = batch.next_observations[t].get(aid, obs_item)
                raw_rew = (batch.infos[t].get(aid, {}) if batch.infos else {}).get("raw_reward", batch.rewards[t].get(aid, 0.0))
                is_term = batch.terminated[t].get(aid, False)
                is_trunc = hasattr(batch, 'truncated') and batch.truncated[t].get(aid, False)
                all_obs.append(obs_item)
                all_next_obs.append(nxt_item)
                all_rewards.append(raw_rew)
                all_dones.append(1.0 if (is_term and not is_trunc) else 0.0)
                earned.append(raw_rew)
            agent_slices.append((aid, times, earned, start, len(all_obs)))

        if not all_obs:
            return steps, ratings, outcomes, 0.0

        # Evaluate obs once, and reuse V(obs[t+1]) wherever next_obs[t] is literally that same object
        v_all = self._predict_values(all_obs)
        next_v_all = torch.empty_like(v_all)
        missing_idx: List[int] = []
        missing_obs: List[Any] = []
        for _, _, _, start, end in agent_slices:
            for k in range(start, end):
                if k + 1 < end and all_next_obs[k] is all_obs[k + 1]:
                    next_v_all[k] = v_all[k + 1]
                else:
                    missing_idx.append(k)
                    missing_obs.append(all_next_obs[k])
        if missing_obs:
            next_v_all[missing_idx] = self._predict_values(missing_obs)

        v_list = v_all.tolist()
        next_v_list = next_v_all.tolist()
        for aid, times, earned, start, end in agent_slices:
            v = v_list[start:end]
            next_v = next_v_list[start:end]
            outcomes += self._episode_outcomes(aid, times, earned, batch, next_v[-1])
            ret, worth = next_v[-1], [0.0] * len(times)
            for i in reversed(range(len(times))):
                t = times[i]
                if batch.truncated[t].get(aid, False):
                    ret = next_v[i]
                elif batch.terminated[t].get(aid, False):
                    ret = 0.0
                ret = earned[i] + self.config.gamma * ret
                worth[i] = max(0.0, ret - v[i])
            for t in times:
                for name in ("observations", "actions", "rewards", "terminated", "truncated"):
                    getattr(steps, name).append({aid: getattr(batch, name)[t][aid]})
                steps.next_observations.append({aid: batch.next_observations[t].get(aid, batch.observations[t][aid])})
                steps.infos.append({})
            ratings += worth

        _, loss = self._update_critic(all_obs, all_rewards, all_dones, next_v_all)
        average = self._population_average()
        if average is not None:
            self._best = max(self._best, average)
        return steps, ratings, outcomes, loss

    def _episode_outcomes(self, aid: str, times: List[int], earned: List[float], batch: ExperienceBatch,
                          estimate: float) -> List[float]:
        """Total reward of the episode each step belongs to; also records finished episodes."""
        recent = self._recent.setdefault(aid, deque(maxlen=self.config.window))
        outcomes: List[float] = []
        total = self._running.get(aid, 0.0)  # earned by this episode in earlier batches
        for i, (t, reward) in enumerate(zip(times, earned)):
            total += reward
            if batch.terminated[t].get(aid, False) or batch.truncated[t].get(aid, False):
                recent.append(total)
                outcomes += [total] * (i + 1 - len(outcomes))
                total = 0.0
        self._running[aid] = total
        return outcomes + [total + estimate] * (len(times) - len(outcomes))

    def close(self) -> None:
        self.env.close()
