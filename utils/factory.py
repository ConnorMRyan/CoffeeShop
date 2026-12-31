from __future__ import annotations
import argparse
import os
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Union, Tuple
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP
from envs import SocialEnvWrapper

if TYPE_CHECKING:
    from agents.ppo import PPOAgent
    from core_marl.mediator import CoffeeShopMediator

def make_env(name: str, params: Dict[str, Any], render_mode: Optional[str] = None, seed: Optional[int] = None) -> SocialEnvWrapper:
    """Factory function to instantiate the correct environment wrapper."""
    name = name.lower()
    # Convert DictConfig to dict if necessary
    params = dict(params)
    params["render_mode"] = render_mode
    
    if name == "overcooked":
        from envs.overcooked.wrapper import OvercookedSocialWrapper
        env = OvercookedSocialWrapper(**params)
    elif name == "crafter":
        from envs.crafter.wrapper import CrafterWrapper
        env = CrafterWrapper(**params)
    elif name == "nethack":
        from envs.nethack.wrapper import NLESocialWrapper
        env = NLESocialWrapper(**params)
    elif name == "aisaac":
        from envs.aisaac.wrapper import AIsaacWrapper
        env = AIsaacWrapper(**params)
    else:
        raise ValueError(f"Unknown env name: {name!r}")
    
    if seed is not None:
        env.reset(seed=seed)
    return env

def make_agent(name: str, obs_space=None, act_space=None, distributed: bool = False, obs_dim: int | None = None, agent_cfg=None):
    """Factory to create and optionally wrap agents."""
    name = name.lower()
    if name == "ppo":
        from agents.ppo import PPOAgent, PPOConfig
        
        # Map Hydra config to PPOConfig dataclass if provided
        if agent_cfg is not None:
            ppo_config = PPOConfig(
                lr=getattr(agent_cfg, "lr", 3e-4),
                gamma=getattr(agent_cfg, "gamma", 0.99),
                lam=getattr(agent_cfg, "lam", 0.95),
                clip_ratio=getattr(agent_cfg, "clip_eps", 0.2),
                value_coef=getattr(agent_cfg, "c_vf", 0.5),
                entropy_coef=getattr(agent_cfg, "c_ent", 0.01),
                update_epochs=getattr(agent_cfg, "ppo_epochs", 10),
                minibatch_size=getattr(agent_cfg, "mini_batch_size", 64),
                hidden_size=getattr(agent_cfg, "hidden", 64),
                grad_accumulation_steps=getattr(agent_cfg, "grad_accumulation_steps", 1),
            )
        else:
            ppo_config = None

        agent = PPOAgent(obs_space, act_space, config=ppo_config)
        if distributed:
            # Wrap model in DDP. 
            # - find_unused_parameters=True: Social updates (BC) only use the Actor head.
            # - We remove static_graph=True because the alternating between partial (BC)
            #   and full (PPO) forward passes violates static graph assumptions.
            agent.model = DDP(agent.model, find_unused_parameters=True)
        return agent
    
    if name == "sac":
        from agents.sac import SACAgent
        return SACAgent(obs_space, act_space)
    
    raise ValueError(f"Unknown agent name: {name}")

def make_actors(runner: "VectorSocialRunner", mediator: CoffeeShopMediator, cfg: DictConfig, distributed: bool = False) -> Dict[str, Any]:
    """Factory to create SocialActor (PPOAgent) instances."""
    from core_marl.social_actor import SocialActor, SocialActorConfig
    
    actors = {}
    for aid in runner.agent_ids:
        base_agent = make_agent(
            name=cfg.agent.name,
            obs_space=runner.envs[0].obs_space, # Runner should expose spaces
            act_space=runner.envs[0].act_space,
            distributed=distributed,
            agent_cfg=cfg.agent
        )
        
        actor_config = SocialActorConfig(
            id=aid,
            omega_init=getattr(cfg.run, "omega_init", 0.1),
            omega_learnable=getattr(cfg.run, "omega_learnable", False)
        )
        actors[aid] = SocialActor(base_agent, actor_config)
    return actors

class VectorSocialRunner:
    """Manages parallel SocialEnvWrapper instances."""
    def __init__(self, make_env_fn, num_envs: int, env_name: str, env_params: Dict[str, Any], render_mode: str | None):
        self.num_envs = num_envs
        self.envs = [make_env_fn(env_name, dict(env_params), render_mode=render_mode) for _ in range(num_envs)]
        # Add rank-based seed offset to sub-environments
        for i, env in enumerate(self.envs):
            rank = int(os.environ.get("RANK", 0))
            env.reset(seed=rank * 1000 + i)
        self.agent_ids = [f"env{e}_agent_{i}" for e in range(num_envs) for i in range(len(self.envs[e].agent_ids))]
        self.obs_dim, self.action_dim, self.global_obs_dim = self.envs[0].obs_dim, self.envs[0].action_dim, self.envs[0].global_obs_dim

    def reset(self):
        obs, infos_all = {}, {}
        for e, env in enumerate(self.envs):
            o, info = env.reset()
            # Cache the agent ID list
            e_aids = env.agent_ids
            for i, local_aid in enumerate(e_aids): obs[f"env{e}_agent_{i}"] = o[local_aid]
            infos_all[e] = info
        return obs, infos_all

    def reset_env(self, env_idx: int): return self.envs[env_idx].reset()

    def step(self, actions: Dict[str, int]) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any], List[int]]:
        next_obs, rewards, terminated, truncated, infos_all = {}, {}, {}, {}, {}
        reset_indices = []
        for e, env in enumerate(self.envs):
            # Heartbeat check and graceful restart if a sub-environment crashed
            if not env.is_alive():
                print(f"Sub-environment {e} (env_idx={e}) timed out. Restarting...")
                env.reset()
                env.heartbeat()
                reset_indices.append(e)

            try:
                # Pre-indexed list of agent IDs is faster than enumerate(env.agent_ids)
                e_aids = env.agent_ids
                env_actions = {local_aid: actions[f"env{e}_agent_{i}"] for i, local_aid in enumerate(e_aids)}
                nobs, r, term, trunc, info = env.step(env_actions)
                env.heartbeat()
                
                for i, local_aid in enumerate(e_aids):
                    gaid = f"env{e}_agent_{i}"
                    next_obs[gaid], rewards[gaid], terminated[gaid], truncated[gaid] = nobs[local_aid], r[local_aid], term[local_aid], trunc[local_aid]
                infos_all[e] = info
            except Exception as ex:
                print(f"Sub-environment {e} crashed with error: {ex}. Gracefully restarting instance...")
                nobs, info = env.reset()
                env.heartbeat()
                reset_indices.append(e)
                for i, local_aid in enumerate(env.agent_ids):
                    gaid = f"env{e}_agent_{i}"
                    next_obs[gaid], rewards[gaid], terminated[gaid], truncated[gaid] = nobs[local_aid], 0.0, False, False
                infos_all[e] = info
        return next_obs, rewards, terminated, truncated, infos_all, reset_indices

    def get_global_obs(self, obs_dict: Dict[str, torch.Tensor], env_idx: int) -> torch.Tensor:
        env = self.envs[env_idx]
        # Avoid list comprehension and intermediate dict if possible, but Wrapper expects dict
        local_obs = {aid: obs_dict[f"env{env_idx}_agent_{i}"] for i, aid in enumerate(env.agent_ids)}
        return env.get_global_obs(local_obs)

    def close(self):
        for env in self.envs: env.close()
