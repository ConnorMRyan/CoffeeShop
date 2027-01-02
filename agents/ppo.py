from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from tensordict import TensorDict, MemoryMappedTensor

from models.common import ImageNet
from models.entity import EntityLayout, EntityMLP

@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    hidden_size: int = 64
    bc_lr: float = 4e-3  # imitation step size at openness 1.0; see results/openness.md
    image_shape: Tuple[int, int, int] | None = None  # (channels, height, width): read observations as images
    defer_values: bool = False  # work out the values PPO needs in one batch, in update(), and not in act()
    buffer_capacity: int = 4096  # per-agent rollout buffer capacity; must be >= run.horizon
    entity_layout: EntityLayout | None = None
    entity_width: int = 16

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int,
                 image_shape: Tuple[int, int, int] | None = None,
                 entity_layout: EntityLayout | None = None, entity_width: int = 16):
        super().__init__()
        if entity_layout is not None:
            if image_shape is not None or obs_dim != entity_layout.obs_dim:
                raise ValueError("Entity encoder needs a matching flat observation layout, not an image")
            self.actor = EntityMLP(entity_layout, hidden_size, act_dim, entity_width)
            self.critic = EntityMLP(entity_layout, hidden_size, 1, entity_width)
            return
        if image_shape is not None:
            self.actor = ImageNet(image_shape, hidden_size, act_dim)
            self.critic = ImageNet(image_shape, hidden_size, 1)
            return
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, act_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, obs: torch.Tensor) -> Tuple[Categorical, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        value = self.critic(obs)
        return dist, value

class RolloutBuffer:
    def __init__(self, capacity: int = 2048, obs_shape: tuple = (96,), act_dim: int = 1):
        if capacity <= 0:
            raise ValueError(f"RolloutBuffer capacity must be positive, got {capacity}")
        self.capacity = capacity
        # Use MemoryMappedTensor for high-throughput zero-copy sharing
        self.data = TensorDict({
            "obs": MemoryMappedTensor.empty((capacity, *obs_shape), dtype=torch.float32),
            "act": MemoryMappedTensor.empty((capacity,), dtype=torch.long),
            "rew": MemoryMappedTensor.empty((capacity,), dtype=torch.float32),
            "val": MemoryMappedTensor.empty((capacity,), dtype=torch.float32),
            "logp": MemoryMappedTensor.empty((capacity,), dtype=torch.float32),
            "term": MemoryMappedTensor.empty((capacity,), dtype=torch.bool),
        }, batch_size=[capacity])
        self.ptr = 0
        self.cut_obs: Dict[int, Any] = {}  # step -> what came after it, where an episode was cut short

    def store(self, obs, act, reward, val, logp, terminal, cut_obs=None):
        """``terminal`` marks the last step of an episode. If the episode was only cut short, by a time
        limit say, ``cut_obs`` is the observation after that step, so that what it was still worth counts."""
        if self.ptr >= self.capacity:
            raise RuntimeError(
                f"RolloutBuffer capacity ({self.capacity}) exceeded; "
                "increase PPOConfig.buffer_capacity to at least the rollout horizon."
            )
        self.data["obs"][self.ptr] = torch.as_tensor(obs)
        self.data["act"][self.ptr] = torch.as_tensor(act)
        self.data["rew"][self.ptr] = torch.as_tensor(reward)
        self.data["val"][self.ptr] = torch.as_tensor(val)
        self.data["logp"][self.ptr] = torch.as_tensor(logp)
        self.data["term"][self.ptr] = torch.as_tensor(terminal)
        if cut_obs is not None:
            self.cut_obs[self.ptr] = cut_obs
        self.ptr += 1

    def get(self, gamma=0.99, lam=0.95, last_val=0.0, cut_vals: Dict[int, float] | None = None):
        """``last_val`` is the value of the observation after the last step; ``cut_vals`` of each in ``cut_obs``."""
        # Slice the valid data
        valid_data = self.data[:self.ptr]
        
        # Compute GAE and returns
        rews = valid_data["rew"].numpy()
        vals = np.append(valid_data["val"].numpy(), last_val)
        terms = valid_data["term"].numpy()
        
        # What the rest of the episode is worth after each step: nothing where it really ended
        next_vals = vals[1:] * (1 - terms)
        for t, val in (cut_vals or {}).items():
            next_vals[t] = val

        adv = np.zeros_like(rews)
        last_gae = 0
        for t in reversed(range(self.ptr)):
            delta = rews[t] + gamma * next_vals[t] - vals[t]
            adv[t] = last_gae = delta + gamma * lam * (1 - terms[t]) * last_gae
            
        ret = adv + vals[:-1]
        
        data = {
            'obs': valid_data["obs"].clone(), # Clone to ensure it's not MM anymore when passed to training
            'act': valid_data["act"].clone(),
            'ret': torch.as_tensor(ret, dtype=torch.float32),
            'adv': torch.as_tensor(adv, dtype=torch.float32),
            'logp': valid_data["logp"].clone()
        }
        self.clear()
        return data

    def clear(self):
        self.ptr = 0
        self.cut_obs.clear()

    def __len__(self):
        return self.ptr

def update_together(agents: Dict[str, "PPOAgent"], last_obs: Dict[str, Any]) -> List[Dict[str, float]]:
    """Update several agents, side by side on a CPU, where small networks gain little from more threads each.

    ``last_obs`` holds each agent's observation after the last step of its rollout.
    """
    seeds = {aid: int(torch.randint(2 ** 62, ())) for aid in agents}

    def update(aid: str) -> Dict[str, float]:
        agent = agents[aid]
        with torch.no_grad():
            last = agent.model.critic(torch.as_tensor(last_obs[aid], dtype=torch.float32, device=agent.device)).item()
        return agent.update(last_vals={aid: last}, generator=torch.Generator().manual_seed(seeds[aid]))

    threads = torch.get_num_threads()
    workers = min(len(agents), threads)
    if workers == 1 or any(agent.device.type != "cpu" for agent in agents.values()):
        return [update(aid) for aid in agents]
    with ThreadPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(threads // workers,)) as pool:
        return list(pool.map(update, agents))


class PPOAgent:
    """PyTorch PPO agent."""

    def __init__(self, obs_space: Any | None = None, act_space: Any | None = None, config: PPOConfig | None = None, obs_dim: int | None = None) -> None:
        self.obs_space = obs_space
        self.act_space = act_space
        self.config = config or PPOConfig()

        # Require valid spaces — fail fast rather than silently building wrong-shaped networks
        if self.obs_space is None:
            raise ValueError("PPOAgent requires obs_space. Pass env.obs_space.")

        if obs_dim is not None:
            # Explicit obs_dim takes priority (e.g. NLE wrapper with custom encoding)
            pass
        elif hasattr(self.obs_space, "shape") and self.obs_space.shape is not None:
            obs_dim = int(np.prod(self.obs_space.shape))
        elif hasattr(self.obs_space, "n"): # Discrete obs space
            obs_dim = self.obs_space.n
        elif hasattr(self.obs_space, "spaces"): # Dict obs space
            raise ValueError(
                "Dict obs_space detected but no obs_dim provided. "
                "Pass obs_dim=env.obs_dim when using environments with custom observation encoding."
            )
        else:
            obs_dim = 96 # default overcooked

        if self.act_space is None or not hasattr(self.act_space, "n"):
            raise ValueError(
                "PPOAgent requires act_space with a .n attribute (discrete action count). "
                "Pass env.act_space when constructing the agent."
            )
        act_dim = self.act_space.n

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(obs_dim, act_dim, self.config.hidden_size, self.config.image_shape,
                                 self.config.entity_layout, self.config.entity_width).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, fused=True)
        # Imitation has its own optimizer, so the two don't disturb each other's
        # running averages. SocialActor.imitate sets its step size from openness.
        self.bc_optimizer = torch.optim.Adam(self.model.actor.parameters(), lr=self.config.bc_lr, fused=True)

        # Buffers allocated on demand in store_transition() to support any number of agents
        obs_shape = obs_space.shape if hasattr(obs_space, "shape") and obs_space.shape is not None else (obs_dim,)
        self._obs_shape = obs_shape
        self.buffers: Dict[str, RolloutBuffer] = {}

    def act(self, obs: Dict[str, Any], deterministic: bool = False) -> Dict[str, Any]:
        """Return actions per agent_id."""
        actions = {}
        for aid, single_obs in obs.items():
            # Ensure we are not creating new tensors on CPU and then moving to GPU in a loop
            # single_obs is typically a numpy array from the wrapper
            o = torch.as_tensor(single_obs, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                if self.config.defer_values:
                    dist, val = Categorical(logits=self.model.actor(o)), None
                else:
                    dist, val = self.model(o)
                a = dist.sample() if not deterministic else dist.probs.argmax(dim=-1)
                logp = dist.log_prob(a)
            # Keep logp and val as floats to avoid tensor overhead in the dict if they are single values
            actions[aid] = {"action": a.item(), "val": 0.0 if val is None else val.item(), "logp": logp.item()}
        return actions

    def get_action_dist(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Get the action distribution for the given observation."""
        dists = {}
        for aid, single_obs in obs.items():
            o = torch.as_tensor(single_obs, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                dist, _ = self.model(o)
                dists[aid] = dist.probs.cpu().numpy()
        return dists

    def store_transition(self, aid: str, obs: Any, act: int, reward: float, val: float, logp: float, terminal: bool,
                         cut_obs: Any = None):
        if aid not in self.buffers:
            self.buffers[aid] = RolloutBuffer(
                capacity=self.config.buffer_capacity,
                obs_shape=self._obs_shape,
            )
        self.buffers[aid].store(obs, act, reward, val, logp, terminal, cut_obs)

    def behavior_cloning_update(self, aid: str, obs_batch: torch.Tensor, act_batch: torch.Tensor, omega: Any) -> torch.Tensor:
        """Calculate auxiliary distillation loss."""
        # Assume tensors are already on the correct device and float/long

        # Simple BC: maximize log_prob of given actions
        dist, _ = self.model(obs_batch)
        logp = dist.log_prob(act_batch)
        
        # Loss modulated by omega.
        loss = -(logp.mean() * omega)
        
        return loss

    def _fill_in_values(self, buf: RolloutBuffer) -> None:
        # The critic hasn't changed since these steps were played, so this is what act() would have said
        with torch.no_grad():
            for i in range(0, len(buf), 512):
                part = slice(i, min(i + 512, len(buf)))
                buf.data["val"][part] = self.model.critic(buf.data["obs"][part].to(self.device)).squeeze(-1).cpu()

    def _cut_values(self, buf: RolloutBuffer) -> Dict[int, float]:
        """What the critic expected after each step where an episode was cut short."""
        if not buf.cut_obs:
            return {}
        obs = torch.stack([torch.as_tensor(o, dtype=torch.float32) for o in buf.cut_obs.values()])
        with torch.no_grad():
            vals = torch.cat([self.model.critic(part.to(self.device)).squeeze(-1).cpu() for part in obs.split(512)])
        return dict(zip(buf.cut_obs, vals.tolist()))

    def update(self, last_vals: Dict[str, float] | None = None, generator: torch.Generator | None = None) -> Dict[str, float]:
        """Perform a training update from accumulated buffers.
        
        last_vals: Map of agent_id to the value of the final observation in the rollout.
        generator: Source of the random minibatch order, if not the global one.
        """
        all_data = []
        
        total_steps = 0
        for aid, buf in self.buffers.items():
            if len(buf) == 0: continue
            if self.config.defer_values:
                self._fill_in_values(buf)
            
            # Use last_vals for bootstrapping if provided, otherwise 0
            last_val = last_vals.get(aid, 0.0) if last_vals else 0.0
            data = buf.get(self.config.gamma, self.config.lam, last_val=last_val, cut_vals=self._cut_values(buf))
            
            # Per-agent advantage normalization (population std avoids NaN on 1-step rollouts)
            adv = data['adv']
            data['adv'] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            
            # Convert dict to TensorDict
            td = TensorDict({
                "obs": data['obs'],
                "act": data['act'],
                "ret": data['ret'],
                "adv": data['adv'],
                "logp": data['logp']
            }, batch_size=[len(data['obs'])])
            
            all_data.append(td)
            
            total_steps += len(data['obs'])
            
        if total_steps == 0:
            return {"loss_policy": 0.0, "loss_value": 0.0}

        # tensordict Integration: Single line cat and move to device
        data = torch.cat(all_data, dim=0).to(self.device)

        # Dataset for minibatch updates using TensorDict
        indices = torch.randperm(total_steps, generator=generator)
        
        avg_pi_loss = 0.0
        avg_v_loss = 0.0
        updates = 0

        for _ in range(self.config.update_epochs):
            for i in range(0, total_steps, self.config.minibatch_size):
                idx = indices[i:i+self.config.minibatch_size]
                batch = data[idx]
                
                dist, val = self.model(batch["obs"])
                logp = dist.log_prob(batch["act"])
                ratio = torch.exp(logp - batch["logp"])
                
                clip_adv = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * batch["adv"]
                loss_pi = -(torch.min(ratio * batch["adv"], clip_adv)).mean()
                loss_v = ((val.squeeze(-1) - batch["ret"])**2).mean() * self.config.value_coef
                loss_ent = -dist.entropy().mean() * self.config.entropy_coef
                
                loss = loss_pi + loss_v + loss_ent
                
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                avg_pi_loss += loss_pi.item()
                avg_v_loss += loss_v.item()
                updates += 1

        return {
            "loss_policy": avg_pi_loss / max(1, updates),
            "loss_value": avg_v_loss / max(1, updates)
        }
