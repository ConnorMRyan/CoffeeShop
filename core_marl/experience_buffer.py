from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import torch
import numpy as np
from tensordict import TensorDict

@dataclass
class ExperienceBatch:
    """Container for a batch of multi-agent experience."""
    observations: List[Dict[str, Any]] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    rewards: List[Dict[str, float]] = field(default_factory=list)
    terminated: List[Dict[str, bool]] = field(default_factory=list)
    truncated: List[Dict[str, bool]] = field(default_factory=list)
    next_observations: List[Dict[str, Any]] = field(default_factory=list)
    infos: List[Dict[str, Any]] = field(default_factory=list)

    def to_tensordict(self) -> TensorDict:
        """Convert the batch to a TensorDict for efficient processing."""
        # Multi-agent dicts are converted to nested TensorDicts
        # Observations: (T, num_agents, obs_dim) or (T, agents) dict
        
        # We need to know the agent IDs to group them properly
        if not self.observations:
            return TensorDict({}, batch_size=[0])
            
        agent_ids = list(self.observations[0].keys())
        T = len(self.observations)
        
        data = {}
        for key in ["observations", "actions", "rewards", "terminated", "truncated", "next_observations"]:
            val_list = getattr(self, key)
            if not val_list: continue
            
            agent_data = {}
            for aid in agent_ids:
                # Stack across time T
                stacked = np.stack([t_dict[aid] for t_dict in val_list])
                agent_data[aid] = torch.as_tensor(stacked)
            
            data[key] = TensorDict(agent_data, batch_size=[T])
            
        return TensorDict(data, batch_size=[T])

@dataclass
class PrioritizedMemory:
    priority: float
    timestamp: int
    data: Tuple[Any, ...]
    
    rank: float  # log of the decayed priority, on a scale shared by all ages
    outcome: float = math.inf  # reward of the whole episode this step came from
    _key: bytes | None = None

    def key(self) -> bytes:
        """Fingerprint of a single-agent step, for ``AdvicePicker``. Worked out on first use."""
        if self._key is None:
            from core_marl.advice import step_key
            obs, actions = self.data[:2]
            (aid, o), = obs.items()
            self._key = step_key(o, actions[aid])
        return self._key

    def __lt__(self, other):
        # We want a min-heap to efficiently discard the lowest ranks during add
        return self.rank < other.rank

class SharedExperienceBuffer:
    """Centralized buffer that holds prioritized shared memories.
    
    Memories are ranked by priority, decayed by age, both when sampling and when
    evicting. Every memory decays at the same rate, so which of two is worth more
    never changes with time. That lets the heap store one fixed rank per memory:
    ``log(priority * gamma_time ** (now - timestamp))`` without the ``now`` part.
    """

    def __init__(self, capacity: int = 10_000, gamma_time: float = 0.999, keep_next_obs: bool = True) -> None:
        self.capacity = capacity
        # Using a heap to automatically sort by highest priority
        self._storage: List[PrioritizedMemory] = []
        self.gamma_time = gamma_time
        self.keep_next_obs = keep_next_obs

    def _rank(self, priority: float, timestamp: int) -> float:
        if priority <= 0:
            return -math.inf
        return math.log(priority) - timestamp * math.log(self.gamma_time)

    def add(self, priorities: List[float], timestamp: int, batch: ExperienceBatch,
            outcomes: List[float] | None = None) -> None:
        """Add a batch of experiences with pre-computed priorities.

        ``outcomes`` holds the episode reward behind each one, for filtering in ``sample``.
        """
        for t, priority in enumerate(priorities):
            # Extract individual transition
            transition = (
                batch.observations[t],
                batch.actions[t],
                batch.rewards[t],
                batch.terminated[t],
                batch.truncated[t],
                batch.next_observations[t] if self.keep_next_obs else {},
                batch.infos[t] if batch.infos else {}
            )
            item = PrioritizedMemory(priority, timestamp, transition, self._rank(priority, timestamp),
                                     math.inf if outcomes is None else outcomes[t])
            
            if len(self._storage) < self.capacity:
                heapq.heappush(self._storage, item)
            else:
                # Use heappushpop to maintain capacity efficiently.
                # Index 0 has the smallest rank, so the new memory replaces it
                # if it ranks higher, and is discarded if it ranks lower.
                heapq.heappushpop(self._storage, item)

    def sample_top(self, current_time: int, n: int = 32) -> ExperienceBatch:
        """Sample the highest priority experiences, applying recency decay.

        Priorities are decayed transiently via a key function — stored
        priorities are NEVER mutated, preventing compounding decay on
        repeated calls.
        """
        def effective_priority(mem: PrioritizedMemory) -> float:
            age = max(0, current_time - mem.timestamp)
            return mem.priority * (self.gamma_time ** age)

        return self._to_batch(heapq.nlargest(n, self._storage, key=effective_priority))

    def prepare_sample(self, min_outcome: float = -math.inf, source: str | None = None,
                       weigh: Callable[[bytes], float] | None = None) -> Tuple[np.ndarray, np.ndarray] | None:
        """Precompute eligible memory indices and normalized sampling probabilities."""
        ranks = np.array([
            m.rank if m.outcome >= min_outcome and (source is None or source in m.data[0]) else -math.inf
            for m in self._storage
        ])
        if weigh is not None:
            factors = np.array([weigh(m.key()) if r > -math.inf else 0.0 for m, r in zip(self._storage, ranks)])
            with np.errstate(divide="ignore"):
                ranks = ranks + np.log(factors)
        valid = np.flatnonzero(np.isfinite(ranks))
        if valid.size == 0:
            return None
        weights = np.exp(ranks[valid] - ranks[valid].max())
        return valid, weights / weights.sum()

    def sample_prepared(self, prepared: Tuple[np.ndarray, np.ndarray], n: int = 32) -> ExperienceBatch:
        """Draw ``n`` memories using precomputed ``(indices, probabilities)`` from ``prepare_sample``."""
        valid, probs = prepared
        picks = np.random.choice(valid, size=n, p=probs)
        return self._to_batch([self._storage[i] for i in picks])

    def sample(self, n: int = 32, min_outcome: float = -math.inf,
               source: str | None = None, weigh: Callable[[bytes], float] | None = None) -> ExperienceBatch:
        """Draw ``n`` memories at random, in proportion to their decayed priority.

        Memories from episodes that earned less than ``min_outcome`` are left out,
        and so is everyone but ``source`` if it is given. ``weigh`` multiplies each
        memory's chance, given its key; 0 rules it out (see ``AdvicePicker``).

        Memories with no priority are never drawn, so the batch is empty when
        nothing in the buffer is worth sharing.
        """
        prepared = self.prepare_sample(min_outcome=min_outcome, source=source, weigh=weigh)
        if prepared is None:
            return ExperienceBatch()
        return self.sample_prepared(prepared, n=n)

    @staticmethod
    def _to_batch(memories: List[PrioritizedMemory]) -> ExperienceBatch:
        obs_list, act_list, rew_list, term_list, trunc_list, next_obs_list, infos_list = [], [], [], [], [], [], []
        
        for mem in memories:
            obs, actions, rewards, terminated, truncated, next_obs, infos = mem.data
            obs_list.append(obs)
            act_list.append(actions)
            rew_list.append(rewards)
            term_list.append(terminated)
            trunc_list.append(truncated)
            next_obs_list.append(next_obs)
            infos_list.append(infos)

        return ExperienceBatch(
            observations=obs_list,
            actions=act_list,
            rewards=rew_list,
            terminated=term_list,
            truncated=trunc_list,
            next_observations=next_obs_list,
            infos=infos_list,
        )

    def __len__(self) -> int:
        return len(self._storage)

class ExperienceBuffer:
    """Simple in-memory multi-agent experience buffer (for local rollout before sharing).

    Uses collections.deque for O(1) append and automatic capacity eviction
    instead of O(n) list.pop(0).
    """
    def __init__(self, capacity: int = 1_000) -> None:
        self.capacity = capacity
        self._storage: deque = deque(maxlen=capacity)

    def add(self, obs, actions, rewards, terminated, truncated, next_obs, infos=None) -> None:
        # deque with maxlen automatically evicts the oldest entry — no pop(0) needed
        self._storage.append((obs, actions, rewards, terminated, truncated, next_obs or {}, infos or {}))

    def clear(self) -> None:
        self._storage.clear()

    def __len__(self) -> int:
        return len(self._storage)

    def export(self) -> ExperienceBatch:
        obs_list, act_list, rew_list, term_list, trunc_list, next_obs_list, infos_list = [], [], [], [], [], [], []
        for obs, actions, rewards, terminated, truncated, next_obs, infos in self._storage:
            obs_list.append(obs)
            act_list.append(actions)
            rew_list.append(rewards)
            term_list.append(terminated)
            trunc_list.append(truncated)
            next_obs_list.append(next_obs)
            infos_list.append(infos)
        return ExperienceBatch(
            observations=obs_list, actions=act_list, rewards=rew_list, terminated=term_list,
            truncated=trunc_list, next_observations=next_obs_list, infos=infos_list,
        )
