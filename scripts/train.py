from __future__ import annotations

import os
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

# Find the repo's own packages when run as a file, without installing the project
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import get_logger, Metrics, TBWriter  # noqa: E402
from agents.ppo import update_together  # noqa: E402
from models.common import ImageNet  # noqa: E402
from utils.checkpointing import Checkpointer  # noqa: E402
from utils.episodes import EpisodeLog  # noqa: E402
from core_marl import CoffeeShopMediator, SocialActor, SocialActorConfig, ExperienceBuffer, SharedExperienceBuffer  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.gate import RETURN, GateConfig, SkillGate  # noqa: E402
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
    from utils.factory import make_env as _factory_make_env

    return _factory_make_env(name, params, seed=seed)


def image_shape(encoder: str, env: SocialEnvWrapper):
    """The image size to build a network for, or None for a plain one."""
    if encoder not in ("auto", "mlp", "cnn"):
        raise ValueError(f"encoder must be auto, mlp or cnn, got {encoder!r}")
    if encoder == "cnn" and env.image_shape is None:
        raise ValueError("encoder=cnn needs a world that is seen as images")
    return None if encoder == "mlp" else env.image_shape


def resolve_shared_reward(env_cfg: DictConfig, env: SocialEnvWrapper) -> bool:
    """Default to unshared rewards when agents run independent episodes."""
    explicit = env_cfg.get("shared_reward", None)
    if explicit is not None:
        return bool(explicit)
    return not bool(getattr(env, "independent_episodes", False))


def resolve_earned_trust(cfg: DictConfig, env: SocialEnvWrapper) -> bool:
    """On by default where agents play their own episodes, unless another setting already says whom to copy.

    Agents that share one reward, as in Overcooked, all seem equally good, so they would never find a teacher.
    """
    setting = cfg.mediator.get("earned_trust", "auto")
    if setting != "auto":
        return bool(setting)
    chosen = cfg.run.get("copy_from", "everyone") != "everyone" or cfg.mediator.get("skill_gate", False)
    return bool(getattr(env, "independent_episodes", False)) and not chosen


def make_agent(name: str, obs_space=None, act_space=None, distributed: bool = False, obs_dim: int | None = None, agent_cfg=None,
               image_shape=None, buffer_capacity: int | None = None):
    name = name.lower()
    if name == "ppo":
        from agents.ppo import PPOAgent, PPOConfig
        capacity = PPOConfig.buffer_capacity if buffer_capacity is None else max(PPOConfig.buffer_capacity, int(buffer_capacity))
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
                buffer_capacity=capacity,
            )
        elif buffer_capacity is not None:
            config = PPOConfig(buffer_capacity=capacity)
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
        shared_reward=resolve_shared_reward(cfg.env, env),
        baseline_filter=cfg.mediator.get("baseline_filter", True),
        gossip_dampener=cfg.mediator.get("gossip_dampener", False),
        image_shape=image_shape(cfg.mediator.get("encoder", "auto"), env),
    )
    mediator = CoffeeShopMediator(env, config=mediator_cfg)
    trust = EarnedTrust() if resolve_earned_trust(cfg, env) else None
    gate = SkillGate(GateConfig(first=cfg.mediator.get("gate_first_success", True))) if cfg.mediator.get("skill_gate", False) else None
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
            buffer_capacity=cfg.run.horizon,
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
    if gate and (trust or copy_from == "self"):
        raise ValueError("mediator.skill_gate chooses whom to copy, so use it without earned_trust and copy_from=self")

    # ── Checkpointing ────────────────────────────────────────────────────────
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    ckpt_dir = os.path.join(original_cwd, "checkpoints", cfg.run_id)
    study_audit = bool(cfg.run.get("study_audit", False))
    if study_audit:
        if world_size != 1 or cfg.env.name != "isaac_rl" or cfg.run.get("resume_checkpoint") is not None:
            raise ValueError("Audited studies must be fresh, local, single-process Isaac-RL runs")
        if cfg.get("gcs", {}).get("bucket") or mediator_cfg.shared_reward or not cfg.env.get("batched", False):
            raise ValueError("Audited studies require local checkpoints, batch stepping and unshared rewards")
        if not getattr(env, "_use_batch", False):
            raise ValueError("Audited study requested batching but actual wrapper did not enable it")
        Path(ckpt_dir).mkdir(parents=True, exist_ok=False)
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
    if resume_ckpt is None and not study_audit:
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
        if gate and ckpt.get("gate"):
            gate.load_state_dict(ckpt["gate"])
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
    shared_buffer = SharedExperienceBuffer(capacity=5000, gamma_time=0.999)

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

    bc_updates = {aid: 0 for aid in actors}
    bc_zero_lr_updates = {aid: 0 for aid in actors}
    bc_updates_by_skill: Dict[str, int] = {}
    bc_teacher_pairs: Dict[str, int] = {}
    gate_lessons_by_skill: Dict[str, int] = {}
    gate_teacher_skill_updates: Dict[str, int] = {}
    ep_running_unlocked: Dict[str, set] = {aid: set() for aid in actors}
    ep_running_opps: Dict[str, set] = {aid: set() for aid in actors}
    train_skill_eligible: Dict[str, int] = {}
    train_skill_unlocked: Dict[str, int] = {}
    train_episodes_observed = 0
    meetings = 0
    with TBWriter(Path(output_dir) / "tensorboard", enabled=cfg.run.get("tensorboard", True), rank=rank) as tb:
        for t in range(resume_step, cfg.run.steps):
            if ahead and t == played_until:
                next_update = (t // cfg.run.horizon + 1) * cfg.run.horizon
                played_until = min(cfg.run.steps, next_update, next_meeting)
                env.play_ahead({aid: agent.model.actor for aid, agent in agents.items()}, played_until - t)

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
            next_obs, rewards, terminated, truncated, infos = mediator.step(env_actions)
            if not env.independent_episodes and (any(terminated.values()) or any(truncated.values())):
                # Everyone is reset below, so this is the last step of every agent's episode
                truncated = {aid: truncated[aid] or not terminated[aid] for aid in truncated}

            # 3. Store local transitions for PPO AND for social sharing
            done = {aid: terminated[aid] or truncated[aid] for aid in mediator.agent_ids}
            if study_audit:
                for aid in mediator.agent_ids:
                    a_info = (infos or {}).get(aid, {})
                    if "opportunities" in a_info:
                        ep_running_opps[aid].update(a_info["opportunities"])
                    ep_running_unlocked[aid].update(a_info.get("unlocked", ()))
                    if done[aid]:
                        ep_running_unlocked[aid].update(a_info.get("achievements", ()))
                        final_opps = ep_running_opps[aid] | ep_running_unlocked[aid]
                        train_episodes_observed += 1
                        for sk in final_opps:
                            train_skill_eligible[sk] = train_skill_eligible.get(sk, 0) + 1
                        for sk in ep_running_unlocked[aid]:
                            train_skill_unlocked[sk] = train_skill_unlocked.get(sk, 0) + 1
                        ep_running_opps[aid] = set()
                        ep_running_unlocked[aid] = set()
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
                torch.set_num_threads(all_threads)
                for aid, losses in zip(agents, update_together(agents, next_obs)):
                    metrics.update(losses)
                    if tb.active:
                        tb.add_scalars({f"ppo/{aid}/{k}": v for k, v in losses.items()}, t + 1)

                # Sync model parameters across ranks after each PPO update.
                # We avoid DDP hooks (which break BC backward); sync param data instead.
                if world_size > 1:
                    for agent in agents.values():
                        for param in agent.model.parameters():
                            dist.all_reduce(param.data, op=dist.ReduceOp.AVG)

            # 5. The Meeting (Asynchronous Social Sharing)
            if t + 1 == next_meeting:
                meetings += 1
                next_meeting = meeting_after(t + 1, resume_step, mtg_start, mtg_end, mtg_warmup)
                torch.set_num_threads(all_threads)
                batch_to_share = local_buffer.export()
                local_buffer.clear()

                steps, ratings, outcomes, critic_loss = mediator.rate_experience(batch_to_share)
                gossip = mediator.gossip_factor()
                metrics.update({"mediator_critic_loss": critic_loss, "gossip_factor": gossip})
                tb.add_scalars({"meeting/critic_loss": critic_loss, "meeting/gossip_factor": gossip}, t + 1)
                meeting_bc = {aid: [] for aid in actors} if tb.active else {}
                teacher_counts = {}  # actual successful imitation calls, by destination/source
                shared_buffer.add(ratings, timestamp=t, batch=steps, outcomes=outcomes)

                if picker:
                    picker.watch(batch_to_share)

                # With earned trust, each agent copies one teacher at a time, or nobody
                teachers = {aid: trust.teacher(aid, mediator.averages()) for aid in actors} if trust else {}
                if trust:
                    metrics.update({f"{aid}_trust": value for aid, value in trust.trust.items()})
                    if tb.active:
                        tb.add_scalars({f"trust/{aid}/score": value for aid, value in trust.trust.items()}, t + 1)
                        tb.add_scalar("trust/learners_with_teacher", sum(v is not None for v in teachers.values()), t + 1)

                # With the gate, an agent copies whoever is ahead of it at some skill, at that skill only
                if gate:
                    gate.watch(batch_to_share)
                plans = {aid: gate.lessons(aid) for aid in actors} if gate else {}
                for aid, plan in plans.items():
                    metrics.update({f"{aid}_lessons": len(plan),
                                    f"{aid}_strength": sum(x[2] for x in plan) / len(plan) if plan else 0.0})
                    if study_audit:
                        for _tchr, sk, _str in plan:
                            gate_lessons_by_skill[sk] = gate_lessons_by_skill.get(sk, 0) + 1

                if tb.active:
                    for aid, plan in plans.items():
                        tb.add_scalar(f"gate/{aid}/lessons", len(plan), t + 1)
                        tb.add_scalar(f"gate/{aid}/mean_strength", sum(x[2] for x in plan) / len(plan) if plan else 0.0, t + 1)
                # Openness 0 turns sharing off, so there is nothing to do
                for _ in range(cfg.run.get("imitation_steps", 8) if cfg.run.get("openness", 0.2) > 0 else 0):
                    for aid, actor in actors.items():
                        if trust and teachers[aid] is None:
                            continue
                        teacher, skill, strength = aid if copy_from == "self" else teachers.get(aid), RETURN, 1.0
                        if gate:
                            if not plans[aid]:
                                continue
                            teacher, skill, strength = plans[aid][np.random.randint(len(plans[aid]))]
                        picked = shared_buffer.sample(n=32, min_outcome=mediator.baseline(aid) if skill == RETURN else -np.inf,
                                                      source=teacher, weigh=picker.weigher(aid) if picker else None,
                                                      skill=None if skill == RETURN else skill)
                        if not picked.observations:
                            continue  # nothing shared is worth this agent copying yet
                        flat_obs = np.stack([o for row in picked.observations for o in row.values()])
                        flat_acts = np.stack([a for row in picked.actions for a in row.values()])
                        device = actor.agent.device
                        loss = actor.imitate(
                            torch.as_tensor(flat_obs, dtype=torch.float32, device=device),
                            torch.as_tensor(flat_acts, dtype=torch.long, device=device),
                            gossip=gossip * strength,
                        )
                        if study_audit:
                            opt = getattr(actor.agent, "bc_optimizer", None)
                            if opt is None or not math.isfinite(float(loss)):
                                raise RuntimeError("Imitation did not complete a finite optimizer update")
                            # SocialActor.imitate returns only after opt.step().
                            # Zero-LR optimizer calls are counted separately.
                            if any(float(g["lr"]) != 0.0 for g in opt.param_groups):
                                bc_updates[aid] += 1
                                sk_key = str(skill)
                                t_key = f"{aid}<-{teacher if teacher is not None else 'everyone'}"
                                bc_updates_by_skill[sk_key] = bc_updates_by_skill.get(sk_key, 0) + 1
                                bc_teacher_pairs[t_key] = bc_teacher_pairs.get(t_key, 0) + 1
                                if gate:
                                    ts_key = f"{t_key}@{sk_key}"
                                    gate_teacher_skill_updates[ts_key] = gate_teacher_skill_updates.get(ts_key, 0) + 1
                            else:
                                bc_zero_lr_updates[aid] += 1
                        metrics.update({f"{aid}_bc_loss": loss, f"{aid}_omega": actor.get_omega()})
                        if tb.active:
                            meeting_bc[aid].append(float(loss))
                            key = (aid, teacher if teacher is not None else "unrestricted")
                            teacher_counts[key] = teacher_counts.get(key, 0) + 1
                if tb.active:
                    for aid, values in meeting_bc.items():
                        tb.add_scalar(f"imitation/{aid}/optimizer_calls", len(values), t + 1)
                        if values:
                            tb.add_scalar(f"imitation/{aid}/mean_bc_loss", sum(values) / len(values), t + 1)
                        tb.add_scalar(f"imitation/{aid}/omega", actors[aid].get_omega(), t + 1)
                    for (aid, teacher), count in teacher_counts.items():
                        tb.add_scalar(f"teachers/{aid}/from_{teacher}_calls", count, t + 1)

            torch.set_num_threads(1)

            # ── Logging ──────────────────────────────────────────────────────────
            metrics.update({"reward": sum(rewards.values())})
            tb.observe(sum(rewards.values()), done, infos)
            if (t + 1) % 100 == 0 or t + 1 == cfg.run.steps:
                summary = episodes.summary() if episodes and tb.active else {}
                if cfg.env.name != "crafter":
                    summary.pop("crafter_score", None)
                tb.periodic(t + 1, summary)

            if (t + 1) % 100 == 0:
                log.info({"step": t + 1, **metrics.mean(), **(episodes.summary() if episodes else {})})

            # Flush metrics to disk periodically so a crash doesn't wipe the history
            # and so in-memory accumulation stays bounded over 1B steps.
            if (t + 1) % metrics_flush_interval == 0:
                metrics.flush(metrics_path)
                tb.flush()

            # ── Checkpointing ────────────────────────────────────────────────────
            if is_main_process and ((t + 1) % checkpoint_interval == 0 or
                                    (study_audit and t + 1 == cfg.run.steps)):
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
                        "gate":              gate.state_dict() if gate else None,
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
        if study_audit:
            budget = env.budget_summary()
            expected = {aid: int(cfg.run.steps) for aid in agents}
            if budget["agent_env_steps"] != expected or budget["total_env_steps"] != sum(expected.values()):
                raise RuntimeError("Wrapper counters disagree with the frozen study budget")
            final = Path(ckpt_dir) / f"checkpoint_{cfg.run.steps}.pt"
            if not final.is_file():
                raise RuntimeError("Final study checkpoint missing")
            h = hashlib.sha256()
            with final.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            from experiments.isaac_sharing import runtime_fingerprint
            artifact = {
                "runtime_fingerprint": runtime_fingerprint(),
                "schema": "coffeeshop-study-training-v1", "complete": True,
                "protocol_sha256": cfg.run.study_protocol_sha,
                "arm": cfg.run.study_arm, "seed": int(cfg.run.seed),
                "config": OmegaConf.to_container(cfg, resolve=True),
                "actual_batched": bool(env._use_batch),
                "actual_shared_reward": bool(mediator_cfg.shared_reward),
                "wrapper_budget": budget, "meetings": meetings,
                "imitation_updates_by_agent": bc_updates,
                "zero_lr_imitation_updates_by_agent": bc_zero_lr_updates,
                "imitation_updates_by_skill": dict(sorted(bc_updates_by_skill.items())),
                "teacher_updates_by_pair": dict(sorted(bc_teacher_pairs.items())),
                "gate_lessons_by_skill": dict(sorted(gate_lessons_by_skill.items())),
                "gate_teacher_skill_updates": dict(sorted(gate_teacher_skill_updates.items())),
                "training_skill_eligibility": {
                    "episodes_observed": train_episodes_observed,
                    "eligible_episodes": dict(sorted(train_skill_eligible.items())),
                    "unlocked_episodes": dict(sorted(train_skill_unlocked.items())),
                    "conditional_rates": {
                        sk: (train_skill_unlocked.get(sk, 0) / elig if elig > 0 else None)
                        for sk, elig in sorted(train_skill_eligible.items())
                    },
                },
                "checkpoint": final.name, "checkpoint_sha256": h.hexdigest(),
            }
            # Only written after loop, final checkpoint and metrics flush succeeded.
            mediator.close()
            path = Path(ckpt_dir) / "study_audit.json"
            with path.open("x", encoding="utf-8") as f:
                json.dump(artifact, f, indent=2, allow_nan=False)
                f.write("\n")
        else:
            mediator.close()
        log.info("Training complete.")

if __name__ == "__main__":
    main()

