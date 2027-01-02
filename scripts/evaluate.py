"""Plays full episodes with the agents saved by scripts/train.py and reports how they did.

    python scripts/evaluate.py env=crafter run_id=my_run eval.episodes=20

Give it the same env, agent and run_id settings as the training run. Nothing is trained, and the
run's own files aren't changed. Every episode is listed in evaluation.jsonl in Hydra's output folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

# Find the repo's own packages when run as a file, without installing the project
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train import entity_layout, image_shape, make_agent, make_env  # noqa: E402
from utils import get_logger  # noqa: E402
from utils.checkpointing import Checkpointer  # noqa: E402
from utils.episodes import EpisodeLog, read_episodes  # noqa: E402


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.eval.episodes < 1:
        raise SystemExit("eval.episodes must be at least 1")
    log = get_logger()
    torch.set_num_threads(1)  # fastest when choosing one action at a time
    torch.manual_seed(cfg.eval.seed)

    checkpointer = Checkpointer(
        dirpath=os.path.join(hydra.utils.get_original_cwd(), "checkpoints", cfg.run_id),
        gcs_bucket=cfg.gcs.bucket,
        gcs_prefix=f"{cfg.gcs.prefix}/{cfg.run_id}",
    )
    name = cfg.eval.checkpoint or checkpointer.latest()
    if name is None:
        raise SystemExit(f"No checkpoint in {checkpointer.dirpath}. Set run_id to the training run's.")
    ckpt = checkpointer.load(name)
    log.info(f"Evaluating {name}, saved at step {ckpt['step']}")

    env_params = {k: v for k, v in cfg.env.items() if k not in ("name", "shared_reward")}
    env = make_env(cfg.env.name, env_params, seed=cfg.eval.seed)
    try:
        agents = {}
        for aid in env.agent_ids:
            agents[aid] = make_agent(
                cfg.agent.name, env.obs_space, env.act_space, obs_dim=getattr(env, "obs_dim", None),
                agent_cfg=cfg.agent, image_shape=image_shape(cfg.agent.get("encoder", "auto"), env),
                entity_layout=entity_layout(cfg.agent.get("encoder", "auto"), env))
            # Older checkpoints hold one network for everyone
            saved = ckpt["agents"][aid] if "agents" in ckpt else ckpt
            agents[aid].model.load_state_dict(saved["model"])

        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        episodes = EpisodeLog(os.path.join(output_dir, "evaluation.jsonl"), achievements=getattr(env, "achievements", ()),
                              window=cfg.eval.episodes * len(agents))
        # Every agent plays the same number of episodes. Stopping at a total instead would
        # favor short ones, since agents in worlds of their own finish at different times.
        left = dict.fromkeys(agents, cfg.eval.episodes)
        obs, _ = env.reset()
        step = 0
        while left:
            step += 1
            actions = {aid: agents[aid].act({aid: obs[aid]}, cfg.eval.deterministic)[aid]["action"] for aid in left}
            obs, rewards, terminated, truncated, infos = env.step(actions)
            done = {aid: terminated[aid] or truncated[aid] for aid in left}
            if not env.independent_episodes:
                done = dict.fromkeys(left, any(done.values()))
            episodes.add(step, {aid: rewards[aid] for aid in left}, done, infos)
            left = {aid: n - done[aid] for aid, n in left.items() if n > done[aid]}
            if env.independent_episodes:
                obs.update({aid: env.reset_agent(aid) for aid in left if done[aid]})
            elif any(done.values()) and left:
                obs, _ = env.reset()
    finally:
        env.close()

    rows = read_episodes(episodes.path)
    for aid in agents:
        returns = [row["return"] for row in rows if row["agent"] == aid]
        log.info(f"{aid}: mean return {sum(returns) / len(returns):.3f} over {len(returns)} episodes")
    log.info(" ".join(f"{k}={v:.3f}" for k, v in episodes.summary().items()))
    log.info(f"Every episode is in {episodes.path}")


if __name__ == "__main__":
    main()
