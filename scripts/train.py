from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig

# Find the repo's own packages when run as a file, without installing the project
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import get_logger, Metrics  # noqa: E402
from agents.ppo import update_together  # noqa: E402
from models.common import ImageNet  # noqa: E402
from utils.checkpointing import Checkpointer  # noqa: E402
from utils.episodes import EpisodeLog  # noqa: E402
from core_marl import CoffeeShopMediator, SocialActor, SocialActorConfig, ExperienceBuffer, SharedExperienceBuffer  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.trust import EarnedTrust  # noqa: E402
from core_marl.advice import AdvicePicker  # noqa: E402
from envs import SocialEnvWrapper  # noqa: E402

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

def make_env(name: str, params: Dict[str, Any], seed: Optional[int] = None) -> SocialEnvWrapper:
    name = name.lower()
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
    elif name == "needle":
        from envs.needle.wrapper import NeedleWrapper
        env = NeedleWrapper(**params)
    else:
        raise ValueError(f"Unknown env name: {name}")
    
    if seed is not None:
        env.reset(seed=seed)
    return env


def image_shape(encoder: str, env: SocialEnvWrapper):
    """The image size to build a network for, or None for a plain one."""
    if encoder not in ("auto", "mlp", "cnn"):
        raise ValueError(f"encoder must be auto, mlp or cnn, got {encoder!r}")
    if encoder == "cnn" and env.image_shape is None:
        raise ValueError("encoder=cnn needs a world that is seen as images")
    return None if encoder == "mlp" else env.image_shape


def make_agent(name: str, obs_space=None, act_space=None, distributed: bool = False, obs_dim: int | None = None, agent_cfg=None,
               image_shape=None):
    name = name.lower()
    if name == "ppo":
        from agents.ppo import PPOAgent, PPOConfig
        config = None
        if agent_cfg is not None:
            config = PPOConfig(
                lr=agent_cfg.lr,
                gamma=agent_cfg.gamma,
                lam=agent_cfg.lam,
                clip_ratio=agent_cfg.clip_eps,
                value_coef=agent_cfg.c_vf,
                entropy_coef=agent_cfg.c_ent,
                update_epochs=agent_cfg.ppo_epochs,
                minibatch_size=agent_cfg.mini_batch_size,
                hidden_size=agent_cfg.hidden,
                bc_lr=agent_cfg.get("bc_lr", PPOConfig.bc_lr),
                image_shape=image_shape,
                defer_values=True,
            )
        # Do NOT wrap in DDP. DDP registers hooks directly on parameter tensors,
        # so any backward (including BC on model.module) fires the allreduce hooks.
        # After zero_grad(set_to_none=True) the deferred/pending allreduce sees
        # None gradients and crashes. Instead we sync parameters manually after
        # each PPO update via dist.all_reduce (see train loop).
        return PPOAgent(obs_space, act_space, config=config, obs_dim=obs_dim)
    raise ValueError(f"Unknown agent name: {name}")


def meeting_after(step: int, resume_step: int, start: int, end: int, warmup: int) -> int:
    """The step count of the first meeting after ``step``.

    The gap between meetings grows from ``start`` to ``end`` over ``warmup`` steps, counted
    from where this process started. Without a warmup it stays at ``start``.
    """
    if warmup <= 0:
        return (step // start + 1) * start
    return step + int(start + min(1.0, (step - resume_step) / warmup) * (end - start))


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
    
    # Everything in conf/env/<name>.yaml goes to the environment, except these two
    env_params = {k: v for k, v in cfg.env.items() if k not in ("name", "shared_reward")}

    env = make_env(cfg.env.name, env_params, seed=env_seed)

    # Build mediator with config from YAML (critic_hidden / critic_lr map to MediatorConfig fields)
    mediator_cfg = MediatorConfig(
        hidden_size=cfg.mediator.critic_hidden,
        learning_rate=cfg.mediator.critic_lr,
        gamma=cfg.mediator.gamma,
        shared_reward=cfg.env.get("shared_reward", True),
        baseline_filter=cfg.mediator.get("baseline_filter", True),
        gossip_dampener=cfg.mediator.get("gossip_dampener", False),
        image_shape=image_shape(cfg.mediator.get("encoder", "auto"), env),
    )
    mediator = CoffeeShopMediator(env, config=mediator_cfg)
    trust = EarnedTrust() if cfg.mediator.get("earned_trust", False) else None
    picker = AdvicePicker() if cfg.mediator.get("picking_advice", False) else None

    # 2. Build one agent, with its own network, per agent ID
    # Pass obs_dim explicitly so Dict obs spaces (e.g. NLE) use the wrapper's
    # pre-computed encoding dimension rather than guessing from the raw obs_space.
    agents = {
        aid: make_agent(
            cfg.agent.name, env.obs_space, env.act_space,
            distributed=(world_size > 1),
            obs_dim=getattr(env, "obs_dim", None),
            agent_cfg=cfg.get("agent", None),
            image_shape=image_shape(cfg.agent.get("encoder", "auto"), env),
        )
        for aid in mediator.agent_ids
    }
    
    # Wrap in SocialActors
    actors = {
        aid: SocialActor(agent, SocialActorConfig(id=aid, omega_init=cfg.run.get("openness", 0.2), omega_learnable=False))
        for aid, agent in agents.items()
    }
    
    metrics = Metrics()

    copy_from = cfg.run.get("copy_from", "everyone")
    if copy_from not in ("everyone", "self"):
        raise ValueError(f"run.copy_from must be everyone or self, got {copy_from!r}")
    if copy_from == "self" and trust:
        raise ValueError("run.copy_from=self leaves no teacher to trust, so turn mediator.earned_trust off")

    # ── Checkpointing ────────────────────────────────────────────────────────
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    ckpt_dir = os.path.join(original_cwd, "checkpoints", cfg.run_id)
    gcs_cfg = cfg.get("gcs", {})
    checkpointer = Checkpointer(
        dirpath=ckpt_dir,
        gcs_bucket=gcs_cfg.get("bucket", None),
        gcs_prefix=f"{gcs_cfg.get('prefix', 'runs')}/{cfg.run_id}",
    )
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
        for aid, agent in agents.items():
            # Older checkpoints hold one network for everyone: start each agent from it
            saved = ckpt["agents"][aid] if "agents" in ckpt else ckpt
            agent.model.load_state_dict(saved["model"])
            agent.optimizer.load_state_dict(saved["optimizer"])
            if "bc_optimizer" in saved:
                agent.bc_optimizer.load_state_dict(saved["bc_optimizer"])
        mediator.critic.load_state_dict(ckpt["mediator_critic"])
        mediator.optimizer.load_state_dict(ckpt["mediator_optimizer"])
        if "mediator_stats" in ckpt:
            mediator.load_stats_state(ckpt["mediator_stats"])
        if trust and ckpt.get("trust"):
            trust.load_state_dict(ckpt["trust"])
        if picker and ckpt.get("picker"):
            picker.load_state_dict(ckpt["picker"])
        resume_step = int(ckpt["step"])
        log.info({"msg": f"Resumed at step {resume_step}"})

    # One line per finished episode, next to the checkpoints so that a resumed run carries on with it
    episodes = None
    if is_main_process:
        episodes_path = os.path.join(ckpt_dir, "episodes.jsonl")
        if resume_step and not os.path.exists(episodes_path):
            checkpointer._gcs_download("episodes.jsonl", episodes_path)
        episodes = EpisodeLog(episodes_path, resume_step, getattr(env, "achievements", ()))

    # ── Dynamic meeting interval ─────────────────────────────────────────────
    # Linearly warm the interval from meeting_interval → meeting_interval_end
    # over meeting_interval_warmup steps. This lets the shared buffer fill
    # quickly early in training, then reduces sync overhead for the long tail.
    mtg_start   = cfg.run.meeting_interval
    mtg_end     = cfg.run.get("meeting_interval_end",    mtg_start)
    mtg_warmup  = cfg.run.get("meeting_interval_warmup", 0)

    # ── Buffers ──────────────────────────────────────────────────────────────
    # local_buffer must hold the longest gap between meetings, or the deque
    # silently drops older entries and the mediator never sees them.
    local_buffer  = ExperienceBuffer(capacity=max(mtg_start, mtg_end))
    # Imitation only needs (obs, action), so dropping next_obs halves shared buffer RAM
    shared_buffer = SharedExperienceBuffer(capacity=5000, gamma_time=0.999, keep_next_obs=False)
    profile = bool(cfg.run.get("profile", False))
    phase_time: Dict[str, float] = {}

    def _add_time(name: str, started: float) -> None:
        if profile:
            phase_time[name] = phase_time.get(name, 0.0) + (time.perf_counter() - started)

    # A resumed run carries on in new worlds instead of replaying its first ones
    # Choosing one action at a time is fastest on one CPU thread, above all while the
    # environments run in other processes. Training on batches uses them all.
    all_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    obs, infos = mediator.reset(seed=env_seed + resume_step if resume_step else None)

    # The step count at which the next meeting happens
    next_meeting = meeting_after(resume_step, resume_step, mtg_start, mtg_end, mtg_warmup)

    # Agents with worlds of their own can play on by themselves until a network next changes
    ahead = hasattr(env, "play_ahead") and all(isinstance(agent.model.actor, ImageNet) for agent in agents.values())
    played_until = resume_step

    for t in range(resume_step, cfg.run.steps):
        if ahead and t == played_until:
            t0 = time.perf_counter() if profile else 0.0
            next_update = (t // cfg.run.horizon + 1) * cfg.run.horizon
            played_until = min(cfg.run.steps, next_update, next_meeting)
            env.play_ahead({aid: agent.model.actor for aid, agent in agents.items()}, played_until - t)
            if profile:
                _add_time("time_play", t0)

        # 1. Actors act
        env_actions = {}
        act_info_dict = {}
        planned = env.planned_actions() if ahead else None

        for aid, actor in actors.items():
            act_info = planned[aid] if ahead else actor.act(obs[aid])
            if act_info is not None:
                act_info_dict[aid] = act_info
                env_actions[aid] = act_info["action"]

        # 2. Env step
        t0 = time.perf_counter() if profile else 0.0
        next_obs, rewards, terminated, truncated, infos = mediator.step(env_actions)
        if profile:
            _add_time("time_step", t0)
        if not env.independent_episodes and (any(terminated.values()) or any(truncated.values())):
            # Everyone is reset below, so this is the last step of every agent's episode
            truncated = {aid: truncated[aid] or not terminated[aid] for aid in truncated}

        # 3. Store local transitions for PPO AND for social sharing
        done = {aid: terminated[aid] or truncated[aid] for aid in mediator.agent_ids}
        if episodes:
            episodes.add(t + 1, mediator.raw_rewards, done, infos)
        local_buffer.add(obs, env_actions, rewards, terminated, truncated, next_obs, infos)

        for aid in mediator.agent_ids:
            if aid in act_info_dict:
                agents[aid].store_transition(
                    aid=aid, obs=obs[aid], act=act_info_dict[aid]["action"],
                    reward=rewards[aid], val=act_info_dict[aid]["val"],
                    logp=act_info_dict[aid]["logp"], terminal=done[aid],
                    cut_obs=next_obs[aid] if truncated[aid] and not terminated[aid] else None,
                )

        # 4. Trigger PPO Update
        if (t + 1) % cfg.run.horizon == 0:
            t0 = time.perf_counter() if profile else 0.0
            torch.set_num_threads(all_threads)
            for losses in update_together(agents, next_obs):
                metrics.update(losses)
            if profile:
                _add_time("time_ppo", t0)

            # Sync model parameters across ranks after each PPO update.
            # We avoid DDP hooks (which break BC backward); sync param data instead.
            if world_size > 1:
                for agent in agents.values():
                    for param in agent.model.parameters():
                        dist.all_reduce(param.data, op=dist.ReduceOp.AVG)

        # 5. The Meeting (Asynchronous Social Sharing)
        if t + 1 == next_meeting:
            t0 = time.perf_counter() if profile else 0.0
            next_meeting = meeting_after(t + 1, resume_step, mtg_start, mtg_end, mtg_warmup)
            torch.set_num_threads(all_threads)
            batch_to_share = local_buffer.export()
            local_buffer.clear()

            steps, ratings, outcomes, critic_loss = mediator.rate_experience(batch_to_share)
            gossip = mediator.gossip_factor()
            metrics.update({"mediator_critic_loss": critic_loss, "gossip_factor": gossip})
            shared_buffer.add(ratings, timestamp=t, batch=steps, outcomes=outcomes)

            if picker:
                picker.watch(batch_to_share)

            # With earned trust, each agent copies one teacher at a time, or nobody
            teachers = {aid: trust.teacher(aid, mediator.averages()) for aid in actors} if trust else {}
            if trust:
                metrics.update({f"{aid}_trust": value for aid, value in trust.trust.items()})
            if profile:
                _add_time("time_mediator", t0)

            # Openness 0 turns sharing off, so there is nothing to do
            imitation_steps = cfg.run.get("imitation_steps", 8) if cfg.run.get("openness", 0.2) > 0 else 0
            if imitation_steps > 0:
                t1 = time.perf_counter() if profile else 0.0
                # Filter the buffer once per agent and draw all batches on the main thread
                agent_batches: Dict[str, list] = {}
                for aid, actor in actors.items():
                    if trust and teachers[aid] is None:
                        continue
                    prepared = shared_buffer.prepare_sample(
                        min_outcome=mediator.baseline(aid),
                        source=aid if copy_from == "self" else teachers.get(aid),
                        weigh=picker.weigher(aid) if picker else None,
                    )
                    if prepared is None:
                        continue  # nothing shared is worth this agent copying yet
                    batches = []
                    for _ in range(imitation_steps):
                        picked = shared_buffer.sample_prepared(prepared, n=32)
                        obs_items = [o for row in picked.observations for o in row.values()]
                        act_items = [a for row in picked.actions for a in row.values()]
                        if isinstance(obs_items[0], torch.Tensor):
                            obs_t = torch.stack(obs_items)
                        else:
                            obs_t = torch.as_tensor(np.stack(obs_items))
                        if obs_t.dtype != torch.uint8 and obs_t.dtype != torch.float32:
                            obs_t = obs_t.to(torch.float32)
                        batches.append((obs_t, torch.as_tensor(np.stack(act_items), dtype=torch.long)))
                    agent_batches[aid] = batches

                def _imitate_agent(aid: str):
                    actor = actors[aid]
                    device = actor.agent.device
                    return aid, [
                        actor.imitate(obs_t.to(device), act_t.to(device), gossip=gossip)
                        for obs_t, act_t in agent_batches[aid]
                    ]

                if agent_batches:
                    workers = min(len(agent_batches), all_threads)
                    use_pool = workers > 1 and all(actors[a].agent.device.type == "cpu" for a in agent_batches)
                    if use_pool:
                        with ThreadPoolExecutor(workers, initializer=torch.set_num_threads,
                                                initargs=(max(1, all_threads // workers),)) as pool:
                            results = list(pool.map(_imitate_agent, agent_batches))
                    else:
                        results = [_imitate_agent(aid) for aid in agent_batches]
                    for aid, losses in results:
                        omega = actors[aid].get_omega()
                        for loss in losses:
                            metrics.update({f"{aid}_bc_loss": loss, f"{aid}_omega": omega})
                if profile:
                    _add_time("time_imitate", t1)

        torch.set_num_threads(1)

        # ── Logging ──────────────────────────────────────────────────────────
        metrics.update({"reward": sum(rewards.values())})

        if (t + 1) % 100 == 0:
            log.info({"step": t + 1, **metrics.mean(), **(episodes.summary() if episodes else {}),
                      **(phase_time if profile else {})})

        # Flush metrics to disk periodically so a crash doesn't wipe the history
        # and so in-memory accumulation stays bounded over 1B steps.
        if (t + 1) % metrics_flush_interval == 0:
            metrics.flush(metrics_path)

        # ── Checkpointing ────────────────────────────────────────────────────
        if is_main_process and (t + 1) % checkpoint_interval == 0:
            checkpointer.save(
                {
                    "agents": {
                        aid: {
                            "model":        agent.model.state_dict(),
                            "optimizer":    agent.optimizer.state_dict(),
                            "bc_optimizer": agent.bc_optimizer.state_dict(),
                        }
                        for aid, agent in agents.items()
                    },
                    "mediator_critic":   mediator.critic,
                    "mediator_optimizer": mediator.optimizer,
                    "mediator_stats":    mediator.stats_state(),
                    "trust":             trust.state_dict() if trust else None,
                    "picker":            picker.state_dict() if picker else None,
                    "step":              t + 1,
                    "rng_torch":         torch.get_rng_state(),
                    "rng_numpy":         np.random.get_state(),
                },
                filename=f"checkpoint_{t + 1}.pt",
            )
            checkpointer._gcs_upload(episodes_path, "episodes.jsonl")

        obs = next_obs
        if env.independent_episodes:
            obs = {aid: env.reset_agent(aid) if done[aid] else o for aid, o in obs.items()}
        elif any(done.values()):
            obs, infos = mediator.reset()

    # Final flush of any remaining metrics
    metrics.flush(metrics_path)
    mediator.close()
    log.info("Training complete.")

if __name__ == "__main__":
    main()
