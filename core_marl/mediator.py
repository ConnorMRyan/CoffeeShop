from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import threading
import queue
from envs import SocialEnvWrapper
from utils.space_utils import get_flattened_obs_shape
from core_marl.experience_buffer import ExperienceBatch


@dataclass
class MediatorConfig:
    """Configuration for the CoffeeShop CoffeeShopMediator."""
    shared_reward: bool = True
    hidden_size: int = 64
    gamma: float = 0.99
    learning_rate: float = 1e-3
    eta_init: float = 1.0
    eta_decay: float = 0.999
    eta_min: float = 0.1


class CentralCriticNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_size: int):
        super().__init__()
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
        self._agent_ids = self.env.agent_ids

        # We assume local observation spaces apply to central critic for now
        obs_dim = get_flattened_obs_shape(self.env.obs_space)

        self.critic = CentralCriticNetwork(obs_dim, self.config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.learning_rate)

        self.eta = self.config.eta_init

        # Async processing setup
        self.task_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def _worker(self):
        """Background worker for priority evaluation."""
        while True:
            item = self.task_queue.get()
            if item is None:
                break
            batch, timestamp = item
            try:
                td_errors, critic_loss = self._evaluate_and_prioritize_sync(batch)
                self.result_queue.put((td_errors, critic_loss, batch, timestamp))
            except Exception as e:
                # In production, we should log this properly
                print(f"Mediator worker error: {e}")
                self.result_queue.put((None, 0.0, batch, timestamp))
            self.task_queue.task_done()

    def evaluate_and_prioritize(self, batch: ExperienceBatch, timestamp: int) -> None:
        """Push a batch to the background worker."""
        self.task_queue.put((batch, timestamp))

    def get_results(self) -> Tuple[Optional[torch.Tensor], float, Optional[ExperienceBatch], int]:
        """Collect results from the background worker if available."""
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None, 0.0, None, 0

    def get_eta(self) -> float:
        return self.eta

    def update_eta(self) -> float:
        self.eta = max(self.config.eta_min, self.eta * self.config.eta_decay)
        return self.eta

    @property
    def agent_ids(self) -> List[str]:
        return self._agent_ids

    def reset(self, seed: int | None = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self.env.reset(seed=seed)

    def step(
            self, actions: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any], List[int]]:
        obs, rewards, terminated, truncated, original_infos, reset_indices = self.env.step(actions)

        # Create a safe copy of infos to avoid side effects on the original dict
        infos = {aid: info.copy() if isinstance(info, dict) else info for aid, info in original_infos.items()}

        # CRITICAL FIX 1: Capture raw rewards before any averaging
        self.raw_rewards = rewards.copy()

        # Inject raw rewards into the infos dict so the buffer can natively store them
        for aid in self._agent_ids:
            if aid not in infos:
                infos[aid] = {}
            infos[aid]["raw_reward"] = self.raw_rewards.get(aid, 0.0)

        if self.config.shared_reward:
            # average reward across agents
            if len(rewards) > 0:
                avg = sum(rewards.values()) / len(rewards)
                rewards = {aid: float(avg) for aid in rewards}

        return obs, rewards, terminated, truncated, infos, reset_indices

    def _evaluate_and_prioritize_sync(self, batch: ExperienceBatch) -> Tuple[torch.Tensor, float]:
        """Original synchronous evaluation logic."""
        from utils.space_utils import flatten_obs
        # Vectorized data collection using TensorDict
        td = batch.to_tensordict().to(self.device)
        T = td.batch_size[0]
        num_agents = len(self._agent_ids)

        # Observations: Stack to (T, num_agents, obs_dim) then flatten to (T * num_agents, obs_dim)
        # This preserves the (t=0, aid=0), (t=0, aid=1), ..., (t=T, aid=N) ordering
        # Using TensorDict properties for faster access
        obs_list = [flatten_obs(td["observations"][aid], self.env.obs_space).to(self.device) for aid in self._agent_ids]
        next_obs_list = [flatten_obs(td["next_observations"][aid], self.env.obs_space).to(self.device) for aid in self._agent_ids]
        
        obs = torch.stack(obs_list, dim=1).flatten(0, 1).to(torch.float32)
        next_obs = torch.stack(next_obs_list, dim=1).flatten(0, 1).to(torch.float32)

        # Rewards: use raw_reward from batch.infos if available, else batch.rewards from td
        # Vectorized extraction: Try to get raw_reward from infos, fallback to rewards
        raw_rewards_list = []
        use_raw_reward = batch.infos is not None
        
        for aid in self._agent_ids:
            extracted = False
            if use_raw_reward:
                try:
                    # Narrow try/except to only guard the specific extraction
                    agent_rewards = torch.tensor(
                        [info_t[aid]["raw_reward"] for info_t in batch.infos], 
                        device=self.device
                    )
                    extracted = True
                except (KeyError, TypeError, AttributeError):
                    pass
            
            if not extracted:
                # Fallback to standard rewards from TensorDict
                agent_rewards = td["rewards"][aid]
            
            raw_rewards_list.append(agent_rewards)
            
        raw_rewards = torch.stack(raw_rewards_list, dim=1)

        rew_t = raw_rewards.flatten().unsqueeze(-1).to(torch.float32)

        # Dones: (is_term and not is_trunc)
        # Stack terminated and truncated then flatten
        term_list = [td["terminated"][aid] for aid in self._agent_ids]
        
        # Safe access to truncated, which might have been defaulted in to_tensordict
        if "truncated" in td.keys():
            trunc_list = [td["truncated"][aid] for aid in self._agent_ids]
        else:
            # Fallback if for some reason it's still missing from td (unlikely after to_tensordict update)
            trunc_list = [torch.zeros(T, device=self.device, dtype=torch.bool) for _ in self._agent_ids]
        
        term = torch.stack(term_list, dim=1).flatten().to(torch.float32)
        trunc = torch.stack(trunc_list, dim=1).flatten().to(torch.float32)
        done_t = (term * (1.0 - trunc)).unsqueeze(-1)

        with torch.no_grad():
            next_v = self.critic(next_obs)
            target = rew_t + self.config.gamma * next_v * (1 - done_t)

        current_v = self.critic(obs)
        td_errors = torch.abs(target - current_v).detach()
        loss = nn.functional.mse_loss(current_v, target)

        self.optimizer.zero_grad()
        loss.backward()
        # Add gradient clipping to prevent explosion in diverse multi-agent scenarios
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.optimizer.step()

        # Reshape td_errors back to (T, num_agents) if the caller expects per-timestep social sharing
        # The original code returned a flat tensor of size T * num_agents
        return td_errors.squeeze(-1), loss.item()

    def close(self) -> None:
        self.task_queue.put(None)
        self.worker_thread.join()
        self.env.close()