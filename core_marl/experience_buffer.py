from __future__ import annotations
import random
import pickle
try:
    import lz4.frame as lz4
except ImportError:
    lz4 = None
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import torch
from tensordict import TensorDict

@dataclass
class ExperienceBatch:
    """A batch of transitions for multi-agent interaction."""
    observations: List[Dict[str, Any]]
    actions: List[Dict[str, Any]]
    rewards: List[Dict[str, float]]
    terminated: List[Dict[str, bool]]
    truncated: List[Dict[str, bool]]
    next_observations: List[Dict[str, Any]]
    infos: Optional[List[Dict[str, Any]]] = None

    def to_tensordict(self) -> TensorDict:
        """Convert the batch to a TensorDict for efficient processing."""
        T = len(self.observations)
        if T == 0:
            return TensorDict({}, batch_size=[0])

        # Get all agent IDs across all timesteps (handle dynamic populations)
        agent_ids = set()
        for obs_t in self.observations:
            agent_ids.update(obs_t.keys())
        agent_ids = sorted(list(agent_ids))

        data = {
            "observations": {},
            "next_observations": {},
            "actions": {},
            "rewards": {},
            "terminated": {},
            "truncated": {},
        }

        for aid in agent_ids:
            obs_list = []
            next_obs_list = []
            act_list = []
            rew_list = []
            term_list = []
            trunc_list = []

            for t in range(T):
                # We use .get() with default zero/false to handle missing agents gracefully
                # Observations can be dicts (NetHack) or arrays (Crafter)
                obs_list.append(self.observations[t].get(aid))
                next_obs_list.append(self.next_observations[t].get(aid))
                act_list.append(self.actions[t].get(aid, 0))
                rew_list.append(self.rewards[t].get(aid, 0.0))
                term_list.append(self.terminated[t].get(aid, False))
                trunc_list.append(self.truncated[t].get(aid, False))

            # Convert to tensors. Observations are kept as-is if they are dicts
            # (Mediator/Actor will handle flattening later)
            data["observations"][aid] = obs_list
            data["next_observations"][aid] = next_obs_list
            data["actions"][aid] = torch.tensor(act_list)
            data["rewards"][aid] = torch.tensor(rew_list, dtype=torch.float32)
            data["terminated"][aid] = torch.tensor(term_list, dtype=torch.bool)
            data["truncated"][aid] = torch.tensor(trunc_list, dtype=torch.bool)

        return TensorDict(data, batch_size=[T])

class ExperienceBuffer:
    """Fixed-capacity buffer for local experience collection.
    Supports lz4 compression for memory efficiency.
    """
    def __init__(self, capacity: int, compress: bool = False):
        self.capacity = capacity
        self.compress = compress and lz4 is not None
        self.clear()

    def add(self, obs, act, rew, term, trunc, next_obs, info=None):
        if len(self.observations) < self.capacity:
            if self.compress:
                obs = lz4.compress(pickle.dumps(obs))
                next_obs = lz4.compress(pickle.dumps(next_obs))
            
            self.observations.append(obs)
            self.actions.append(act)
            self.rewards.append(rew)
            self.terminated.append(term)
            self.truncated.append(trunc)
            self.next_observations.append(next_obs)
            if info is not None:
                if self.compress:
                    info = lz4.compress(pickle.dumps(info))
                self.infos.append(info)

    def export(self) -> ExperienceBatch:
        obs_out = self.observations
        nobs_out = self.next_observations
        info_out = self.infos

        if self.compress:
            obs_out = [pickle.loads(lz4.decompress(o)) for o in self.observations]
            nobs_out = [pickle.loads(lz4.decompress(o)) for o in self.next_observations]
            info_out = [pickle.loads(lz4.decompress(i)) for i in self.infos] if self.infos else None

        batch = ExperienceBatch(
            observations=list(obs_out),
            actions=list(self.actions),
            rewards=list(self.rewards),
            terminated=list(self.terminated),
            truncated=list(self.truncated),
            next_observations=list(nobs_out),
            infos=list(info_out) if info_out else None
        )
        return batch

    def clear(self):
        self.observations = []
        self.actions = []
        self.rewards = []
        self.terminated = []
        self.truncated = []
        self.next_observations = []
        self.infos = []

    def __len__(self):
        return len(self.observations)

class SharedExperienceBuffer:
    """Prioritized buffer for cross-agent social sharing."""
    def __init__(self, capacity: int, gamma_time: float = 0.999):
        self.capacity = capacity
        self.gamma_time = gamma_time
        self.buffer: List[tuple] = [] # List of (score, timestamp, ExperienceBatch)

    def add(self, priorities: List[float], timestamp: int, batch: ExperienceBatch):
        # priorities: per-agent or per-step priority
        # For simplicity, use the mean priority of the batch
        score = sum(priorities) / max(1, len(priorities))
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((score, timestamp, batch))
        else:
            # Evict lowest score (gamma-time displacement: older memories have lower effective score)
            # score_eff = score * (gamma_time ^ (current_time - timestamp))
            # For now, just a simple replacement of the minimum
            min_idx = 0
            min_score = self.buffer[0][0]
            for i in range(1, len(self.buffer)):
                if self.buffer[i][0] < min_score:
                    min_score = self.buffer[i][0]
                    min_idx = i
            
            if score > min_score:
                self.buffer[min_idx] = (score, timestamp, batch)

    def sample_top(self, current_time: int, n: int) -> ExperienceBatch:
        """Sample high-priority experiences."""
        if not self.buffer:
            return ExperienceBatch([], [], [], [], [], [])
            
        # For simplicity, return the highest score batch or sample weighted by score
        self.buffer.sort(key=lambda x: x[0], reverse=True)
        top_batches = self.buffer[:n]
        
        # Merge top batches into a single ExperienceBatch
        obs, acts, rews, terms, truncs, nobs, infos = [], [], [], [], [], [], []
        for _, _, batch in top_batches:
            obs.extend(batch.observations)
            acts.extend(batch.actions)
            rews.extend(batch.rewards)
            terms.extend(batch.terminated)
            truncs.extend(batch.truncated)
            nobs.extend(batch.next_observations)
            if batch.infos:
                infos.extend(batch.infos)
        
        return ExperienceBatch(obs, acts, rews, terms, truncs, nobs, infos if infos else None)

    def __len__(self):
        return len(self.buffer)
