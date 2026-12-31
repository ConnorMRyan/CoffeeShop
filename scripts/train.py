from __future__ import annotations

import os
import hydra
from omegaconf import DictConfig, OmegaConf
from typing import Any, Dict, Optional

from utils import get_logger, Metrics
from utils.checkpointing import Checkpointer
from core_marl import CoffeeShopMediator, SocialActor, SocialActorConfig, ExperienceBuffer, SharedExperienceBuffer
from core_marl.mediator import MediatorConfig
from utils.factory import VectorSocialRunner, make_env, make_agent, make_actors
import numpy as np
import torch
import torch.distributed as dist
from einops import rearrange, reduce

# Lazy imports to keep optional deps optional

def setup_distributed(backend: str = "gloo") -> tuple[int, int]:
    if not dist.is_available():
        return 0, 1
    
    # Prioritize 'nccl' backend if CUDA is available to avoid synchronization errors
    if torch.cuda.is_available() and backend == "gloo":
        backend = "nccl"
        
    # Check if we are running under torchrun
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if not dist.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            
            if "cuda" in backend and torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
            else:
                dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
            return rank, world_size
        return dist.get_rank(), dist.get_world_size()
    else:
        # Not running in distributed mode
        return 0, 1

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # 0. Distributed Setup
    rank, world_size = setup_distributed(backend=cfg.run.get("dist_backend", "gloo"))
    is_main_process = (rank == 0)

    # Set deterministic run if seed provided
    if cfg.run.seed is not None:
        torch.manual_seed(cfg.run.seed + rank)
        np.random.seed(cfg.run.seed + rank)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Use hydra.utils.get_original_cwd() for path compatibility
    original_cwd = hydra.utils.get_original_cwd()
    
    log = get_logger()
    if not is_main_process:
        # Suppress logging for non-main processes if needed, 
        # or just let them log with rank prefix.
        pass

    # 1. Build environment and mediator
    # Apply seed offset for diversity in parallel envs
    base_seed = cfg.run.get("seed", 42)
    env_seed = base_seed + rank
    
    env_params = {}
    if cfg.env.name == "overcooked":
        env_params.update(dict(cfg.env.params))

    env = make_env(cfg.env.name, env_params, seed=env_seed)

    # Build mediator with config from YAML (critic_hidden / critic_lr map to MediatorConfig fields)
    mediator_cfg = MediatorConfig(
        hidden_size=cfg.mediator.critic_hidden,
        learning_rate=cfg.mediator.critic_lr,
        gamma=cfg.mediator.gamma,
    )
    mediator = CoffeeShopMediator(env, config=mediator_cfg)

    # 2. Build agents (population)
    actors = make_actors(VectorSocialRunner(make_env, 1, cfg.env.name, env_params, None), mediator, cfg, distributed=(world_size > 1))
    
    # We take the base_agent from the first actor for convenience
    base_agent = list(actors.values())[0].agent
    
    metrics = Metrics()
    if is_main_process and cfg.run.get("wandb", False):
        metrics.init_wandb(
            project=cfg.run.get("wandb_project", "CoffeeShop"),
            name=cfg.run_id,
            config=OmegaConf.to_container(cfg, resolve=True)
        )

    # ── Checkpointing ────────────────────────────────────────────────────────
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    ckpt_dir = os.path.join(original_cwd, "checkpoints", cfg.run_id)
    gcs_cfg = cfg.get("gcs", {})
    checkpointer = Checkpointer(
        dirpath=ckpt_dir,
        gcs_bucket=gcs_cfg.get("bucket", None),
        gcs_prefix=f"{gcs_cfg.get('prefix', 'runs')}/{cfg.run_id}",
    )
    
    # Simple resume logic
    if cfg.run.get("resume", False):
        latest = checkpointer.latest()
        if latest:
            state = checkpointer.load(latest)
            base_agent.model.load_state_dict(state["model"])
            base_agent.optimizer.load_state_dict(state["optimizer"])
            mediator.critic.load_state_dict(state["mediator"])
            logger.info(f"Resumed from {latest}")

    metrics_path = os.path.join(output_dir, f"metrics_rank{rank}.parquet")
    checkpoint_interval  = cfg.run.get("checkpoint_interval",   50_000)
    metrics_flush_interval = cfg.run.get("metrics_flush_interval", 10_000)

    resume_step = 0
    resume_ckpt = cfg.run.get("resume_checkpoint", None)
    if resume_ckpt is None:
        # Auto-resume from the latest checkpoint in the run directory if one exists
        resume_ckpt = checkpointer.latest()
    if resume_ckpt is not None:
        log.info({"msg": f"Resuming from checkpoint: {resume_ckpt}"})
        ckpt = checkpointer.load(resume_ckpt)
        
        # Robust loading for DDP models
        model_state = ckpt["model"]
        if world_size > 1 and not any(k.startswith("module.") for k in model_state.keys()):
            model_state = {f"module.{k}": v for k, v in model_state.items()}
        elif world_size == 1 and any(k.startswith("module.") for k in model_state.keys()):
            model_state = {k.replace("module.", ""): v for k, v in model_state.items()}
            
        base_agent.model.load_state_dict(model_state)
        base_agent.optimizer.load_state_dict(ckpt["optimizer"])
        mediator.critic.load_state_dict(ckpt["mediator_critic"])
        mediator.optimizer.load_state_dict(ckpt["mediator_optimizer"])
        resume_step = int(ckpt["step"])
        log.info({"msg": f"Resumed at step {resume_step}"})

    # ── Dynamic meeting interval ─────────────────────────────────────────────
    # Linearly warm the interval from meeting_interval → meeting_interval_end
    # over meeting_interval_warmup steps. This lets the shared buffer fill
    # quickly early in training, then reduces sync overhead for the long tail.
    mtg_start   = cfg.run.meeting_interval
    mtg_end     = cfg.run.get("meeting_interval_end",    mtg_start)
    mtg_warmup  = cfg.run.get("meeting_interval_warmup", 0)

    # ── Buffers ──────────────────────────────────────────────────────────────
    # local_buffer capacity must be at least meeting_interval so that every
    # transition collected between meetings is visible to the mediator.
    # With capacity < meeting_interval the deque silently drops older entries.
    local_buffer  = ExperienceBuffer(capacity=mtg_end, compress=cfg.run.get("compress", False))
    shared_buffer = SharedExperienceBuffer(capacity=5000, gamma_time=0.999)

    obs, infos = mediator.reset()

    for t in range(resume_step, cfg.run.steps):
        # ── Dynamic meeting interval computation ─────────────────────────────
        if mtg_warmup > 0:
            alpha = min(1.0, (t - resume_step) / mtg_warmup)
            current_meeting_interval = int(mtg_start + alpha * (mtg_end - mtg_start))
        else:
            current_meeting_interval = mtg_start

        # 1. Actors act
        env_actions = {}
        act_info_dict = {}

        for aid, actor in actors.items():
            act_info = actor.act(obs[aid])
            if act_info is not None:
                act_info_dict[aid] = act_info
                env_actions[aid] = act_info["action"]

        # 2. Env step
        next_obs, rewards, terminated, truncated, infos, reset_indices = mediator.step(env_actions)

        # 3. Store local transitions for PPO AND for social sharing
        local_buffer.add(obs, env_actions, rewards, terminated, truncated, next_obs, infos)

        for e_idx in reset_indices:
            # Clear buffers for all agents in the environment that was reset to avoid stale data
            # This is critical to prevent training on discontinuities.
            for i in range(len(mediator.env.envs[e_idx].agent_ids)):
                aid = f"env{e_idx}_agent_{i}"
                if aid in base_agent.buffers:
                    base_agent.buffers[aid].clear()

        for aid in mediator.agent_ids:
            done = terminated[aid] or truncated[aid]
            if aid in act_info_dict:
                base_agent.store_transition(
                    aid=aid, obs=obs[aid], act=act_info_dict[aid]["action"],
                    reward=rewards[aid], val=act_info_dict[aid]["val"],
                    logp=act_info_dict[aid]["logp"], terminal=done
                )

        # 4. Trigger PPO Update
        if (t + 1) % cfg.run.horizon == 0:
            last_vals = {}
            for aid, single_obs in obs.items():
                o = torch.as_tensor(single_obs, dtype=torch.float32, device=base_agent.device)
                with torch.no_grad():
                    _, val = base_agent.model(o)
                    last_vals[aid] = val.item()

            update_metrics = base_agent.update(last_vals=last_vals)
            metrics.update(update_metrics, step=t)

            # Sync model parameters across ranks after each PPO update.
            # We avoid DDP hooks (which break BC backward); sync param data instead.
            if world_size > 1:
                for param in base_agent.model.parameters():
                    dist.all_reduce(param.data, op=dist.ReduceOp.AVG)

        # 5. The Meeting (Asynchronous Social Sharing)
        if (t + 1) % current_meeting_interval == 0:
            batch_to_share = local_buffer.export()
            local_buffer.clear()
            mediator.evaluate_and_prioritize(batch_to_share, timestamp=t)
            
            # Decay η at each meeting to gradually shift from autonomous exploration to social learning
            current_eta = mediator.update_eta()
            metrics.update({"mediator_eta": current_eta}, step=t)

        # Check for async mediator results
        td_errors, critic_loss, shared_batch, shared_time = mediator.get_results()
        if td_errors is not None and td_errors.numel() > 0:
            metrics.update({"mediator_critic_loss": critic_loss}, step=t)
            num_agents = len(mediator.agent_ids)
            if td_errors.numel() == len(shared_batch.observations) * num_agents:
                priorities = reduce(td_errors, '(t a) -> t', 'max', a=num_agents).detach().cpu().tolist()
            else:
                priorities = td_errors.detach().cpu().tolist()
            
            shared_buffer.add(priorities, timestamp=shared_time, batch=shared_batch)

            distillation_batch = shared_buffer.sample_top(current_time=t, n=32)

            flat_obs, flat_acts = [], []
            for b_t in range(len(distillation_batch.observations)):
                for aid in mediator.agent_ids:
                    if aid in distillation_batch.observations[b_t]:
                        flat_obs.append(distillation_batch.observations[b_t][aid])
                        flat_acts.append(distillation_batch.actions[b_t][aid])

            if flat_obs:
                t_obs = torch.as_tensor(np.stack(flat_obs), dtype=torch.float32, device=base_agent.device)
                t_act = torch.as_tensor(np.stack(flat_acts), dtype=torch.long, device=base_agent.device)

                bc_losses = {}
                base_agent.optimizer.zero_grad(set_to_none=True)

                for aid, actor in actors.items():
                    loss = actor.incorporate_shared_experience(t_obs, t_act)
                    loss.backward()
                    bc_losses[f"{aid}_bc_loss"] = loss.item()
                    bc_losses[f"{aid}_omega"] = actor.get_omega()

                base_agent.optimizer.step()
                base_agent.optimizer.zero_grad(set_to_none=True)

                for aid, actor in actors.items():
                    if actor.config.omega_learnable:
                        actor.optimizer.step()
                        actor.optimizer.zero_grad(set_to_none=True)

                metrics.update(bc_losses, step=t)

        # ── Logging ──────────────────────────────────────────────────────────
        metrics.update({"reward": sum(rewards.values())}, step=t)

        if (t + 1) % 100 == 0:
            log.info({"step": t + 1, **metrics.mean()})

        # Flush metrics to disk periodically so a crash doesn't wipe the history
        # and so in-memory accumulation stays bounded over 1B steps.
        if (t + 1) % metrics_flush_interval == 0:
            metrics.flush(metrics_path)

        # ── Checkpointing ────────────────────────────────────────────────────
        if is_main_process and (t + 1) % checkpoint_interval == 0:
            checkpointer.save(
                {
                    "model":             base_agent.model,
                    "optimizer":         base_agent.optimizer,
                    "mediator_critic":   mediator.critic,
                    "mediator_optimizer": mediator.optimizer,
                    "step":              t + 1,
                    "rng_torch":         torch.get_rng_state(),
                    "rng_numpy":         np.random.get_state(),
                },
                filename=f"checkpoint_{t + 1}.pt",
            )

        obs = next_obs
        if any(terminated.values()) or any(truncated.values()):
            obs, infos = mediator.reset()

    # Final flush of any remaining metrics
    metrics.flush(metrics_path)
    mediator.close()
    log.info("Training complete.")

if __name__ == "__main__":
    main()
