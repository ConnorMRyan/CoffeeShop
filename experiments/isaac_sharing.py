"""Matched-seed social-learning study harness for CoffeeShop on Isaac-RL.

Compares five matched-budget arms on identical training seeds and environment
step budgets (without modifying rewards or simulator mechanics):

- ``none``:  independent PPO, no imitation updates (``run.openness=0``)
- ``self``:  self-copy control (``run.copy_from=self``, ``run.openness=0.2``)
- ``fixed``: fixed-openness sharing from everyone (``run.copy_from=everyone``)
- ``trust``: earned trust teacher selection (``mediator.earned_trust=true``)
- ``gate``:  skill-gated sharing (``mediator.skill_gate=true``)

Primary evaluation is stochastic (matching CoffeeShop's training/evaluation
default) on the held-out ``dev`` split; greedy (deterministic) evaluation is
recorded alongside as secondary. The ``test`` split remains locked unless
explicitly unlocked once the study protocol is frozen.

Usage:
    # Freeze / inspect the protocol without launching training:
    python experiments/isaac_sharing.py plan --out results/isaac_sharing_protocol.json

    # Train one (arm, seed) run:
    python experiments/isaac_sharing.py train --arm gate --seed 0 --steps 100000

    # Evaluate a trained run on held-out dev (primary=stochastic, secondary=greedy):
    python experiments/isaac_sharing.py evaluate --run-dir checkpoints/isaac-ranged-gate-s0

    # Aggregate matched-seed results and budget/imitation audit:
    python experiments/isaac_sharing.py report checkpoints --out results/isaac_sharing.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.episodes import read_episodes  # noqa: E402

SCHEMA = "coffeeshop-isaac-sharing-v1"
DEFAULT_OPENNESS = 0.2
DEFAULT_IMITATION_STEPS = 8

ARMS: Dict[str, List[str]] = {
    "none": ["run.openness=0"],
    "self": ["run.copy_from=self", f"run.openness={DEFAULT_OPENNESS}"],
    "fixed": ["run.copy_from=everyone", f"run.openness={DEFAULT_OPENNESS}"],
    "trust": [
        "run.copy_from=everyone",
        f"run.openness={DEFAULT_OPENNESS}",
        "mediator.earned_trust=true",
    ],
    "gate": [
        "run.copy_from=everyone",
        f"run.openness={DEFAULT_OPENNESS}",
        "mediator.skill_gate=true",
    ],
}

COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("gate", "none"),
    ("gate", "self"),
    ("gate", "fixed"),
    ("gate", "trust"),
    ("trust", "none"),
    ("trust", "self"),
    ("fixed", "none"),
    ("fixed", "self"),
    ("self", "none"),
)

MILESTONES: Tuple[str, ...] = (
    "first_hit",
    "first_kill",
    "multi_kill",
    "room_clear",
    "clean_clear",
)


def parse_seeds(raw: str) -> List[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds in {raw!r}")
    return seeds


def parse_arms(raw: str) -> List[str]:
    arms = [part.strip() for part in raw.split(",") if part.strip()]
    if not arms:
        raise ValueError("At least one arm is required")
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}; expected subset of {list(ARMS)}")
    return list(dict.fromkeys(arms))


def run_id_for(mode: str, arm: str, seed: int, prefix: str = "isaac") -> str:
    return f"{prefix}-{mode}-{arm}-s{seed}"


def build_protocol(
    *,
    mode: str = "ranged",
    arms: Sequence[str] = tuple(ARMS.keys()),
    seeds: Sequence[int] = (0, 1, 2),
    steps_per_agent: int = 100_000,
    n_agents: int = 4,
    horizon: int = 1024,
    hidden_size: int = 128,
    meeting_interval: int = 2000,
    imitation_steps: int = DEFAULT_IMITATION_STEPS,
    max_steps: int = 512,
    allow_bombs: bool = False,
    eval_episodes: int = 64,
    include_self_control: bool = True,
) -> Dict[str, Any]:
    selected_arms = [a for a in arms if include_self_control or a != "self"]
    return {
        "schema": SCHEMA,
        "status": "draft_unfrozen",
        "environment": {
            "name": "isaac_rl",
            "mode": mode,
            "train_split": "train",
            "eval_split": "dev",
            "test_split_locked": True,
            "n_agents": int(n_agents),
            "allow_bombs": bool(allow_bombs),
            "max_steps": int(max_steps),
            "shared_reward": False,
        },
        "budget": {
            "steps_per_agent": int(steps_per_agent),
            "total_population_transitions": int(steps_per_agent) * int(n_agents),
            "horizon": int(horizon),
            "meeting_interval": int(meeting_interval),
            "meeting_interval_warmup": 0,
            "imitation_steps_per_meeting": int(imitation_steps),
            "max_possible_imitation_updates_per_agent": (
                (int(steps_per_agent) // int(meeting_interval)) * int(imitation_steps)
            ),
        },
        "model": {
            "agent_hidden": int(hidden_size),
            "mediator_critic_hidden": int(hidden_size),
        },
        "arms": {arm: list(ARMS[arm]) for arm in selected_arms},
        "seeds": [int(s) for s in seeds],
        "evaluation": {
            "primary": "stochastic",
            "secondary": "greedy",
            "episodes_per_agent": int(eval_episodes),
            "total_eval_episodes_per_mode": int(eval_episodes) * int(n_agents),
        },
    }


def build_train_command(
    *,
    arm: str,
    seed: int,
    steps_per_agent: int = 100_000,
    mode: str = "ranged",
    n_agents: int = 4,
    horizon: int = 1024,
    hidden_size: int = 128,
    meeting_interval: int = 2000,
    imitation_steps: int = DEFAULT_IMITATION_STEPS,
    checkpoint_interval: int = 25_000,
    max_steps: int = 512,
    allow_bombs: bool = False,
    run_id: str | None = None,
    hydra_dir: Path | None = None,
    python_exe: str | None = None,
) -> List[str]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {list(ARMS)}")
    rid = run_id or run_id_for(mode, arm, seed)
    cmd = [
        python_exe or sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "env=isaac_rl",
        f"env.mode={mode}",
        "env.split=train",
        f"env.n_agents={int(n_agents)}",
        f"env.allow_bombs={'true' if allow_bombs else 'false'}",
        f"env.max_steps={int(max_steps)}",
        f"agent.hidden={int(hidden_size)}",
        f"mediator.critic_hidden={int(hidden_size)}",
        f"run.steps={int(steps_per_agent)}",
        f"run.horizon={int(horizon)}",
        f"run.meeting_interval={int(meeting_interval)}",
        "run.meeting_interval_warmup=0",
        f"run.imitation_steps={int(imitation_steps)}",
        f"run.checkpoint_interval={int(checkpoint_interval)}",
        f"run.seed={int(seed)}",
        f"run_id={rid}",
        *ARMS[arm],
    ]
    if hydra_dir is not None:
        cmd.append(f"hydra.run.dir={hydra_dir}")
    return cmd


def audit_training_budget(
    *,
    run_dir: Path,
    n_agents: int,
    metrics_parquet: Path | None = None,
    expected_steps_per_agent: int | None = None,
) -> Dict[str, Any]:
    """Record actual environment transitions and imitation updates for a completed run."""
    import torch

    ckpts = sorted(run_dir.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    final_step = 0
    if ckpts:
        ckpt = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        final_step = int(ckpt.get("step", 0))

    episodes = read_episodes(run_dir / "episodes.jsonl")
    per_agent_completed_steps: Dict[str, int] = {f"agent_{i}": 0 for i in range(n_agents)}
    per_agent_episodes: Dict[str, int] = {f"agent_{i}": 0 for i in range(n_agents)}
    for row in episodes:
        aid = row["agent"]
        per_agent_completed_steps[aid] = per_agent_completed_steps.get(aid, 0) + int(row["length"])
        per_agent_episodes[aid] = per_agent_episodes.get(aid, 0) + 1

    imitation_updates_per_agent: Dict[str, int] = {f"agent_{i}": 0 for i in range(n_agents)}
    meetings_recorded = 0
    parquet_path = metrics_parquet or (run_dir / "metrics_rank0.parquet")
    if parquet_path.is_file():
        import polars as pl

        df = pl.read_parquet(parquet_path)
        if "gossip_factor" in df.columns:
            meetings_recorded = int(df["gossip_factor"].drop_nulls().drop_nans().len())
        for col in df.columns:
            if col.endswith("_bc_loss"):
                aid = col.removesuffix("_bc_loss")
                imitation_updates_per_agent[aid] = int(df[col].drop_nulls().drop_nans().len())

    actual_total_transitions = final_step * int(n_agents)
    return {
        "final_world_step": final_step,
        "n_agents": int(n_agents),
        "actual_env_transitions": actual_total_transitions,
        "expected_env_transitions": (
            int(expected_steps_per_agent) * int(n_agents) if expected_steps_per_agent is not None else None
        ),
        "completed_episode_steps_by_agent": per_agent_completed_steps,
        "completed_episodes_by_agent": per_agent_episodes,
        "meetings_recorded": meetings_recorded,
        "imitation_updates_by_agent": imitation_updates_per_agent,
        "total_imitation_updates": int(sum(imitation_updates_per_agent.values())),
    }


def _evaluate_mode(
    ckpt: Mapping[str, Any],
    env_factory: Callable[[], Any],
    *,
    episodes_per_agent: int,
    hidden_size: int,
    deterministic: bool,
    eval_seed: int,
) -> Dict[str, Any]:
    import torch

    from agents.ppo import PPOAgent, PPOConfig

    torch.set_num_threads(1)
    env = env_factory()
    per_agent: Dict[str, Dict[str, Any]] = {}
    try:
        for idx, (aid, saved) in enumerate(ckpt["agents"].items()):
            agent = PPOAgent(
                env.obs_space,
                env.act_space,
                PPOConfig(hidden_size=hidden_size, defer_values=True),
            )
            agent.model.load_state_dict(saved["model"])
            agent.model.eval()
            torch.manual_seed(eval_seed + idx)
            obs, _ = env.reset(seed=eval_seed)
            target_aid = env.agent_ids[0]

            wins: List[bool] = []
            rets: List[float] = []
            kills_list: List[float] = []
            dmgs: List[float] = []
            lens: List[int] = []
            milestone_hits: Dict[str, int] = {m: 0 for m in MILESTONES}

            for ep in range(episodes_per_agent):
                ep_ret = ep_kills = ep_dmg = 0.0
                ep_len = 0
                ep_won = False
                ep_unlocked: set[str] = set()
                while True:
                    action = agent.act({target_aid: obs[target_aid]}, deterministic=deterministic)[target_aid]["action"]
                    obs, rew, term, trunc, info = env.step({target_aid: action})
                    a_info = info[target_aid]
                    ep_ret += float(rew[target_aid])
                    ep_kills += float(a_info.get("kills", 0.0))
                    ep_dmg += float(a_info.get("damage_taken", 0.0))
                    ep_len += 1
                    ep_unlocked.update(a_info.get("unlocked", ()))
                    if term[target_aid] or trunc[target_aid]:
                        ep_won = bool(a_info.get("won", False))
                        ep_unlocked.update(a_info.get("achievements", ()))
                        if ep + 1 < episodes_per_agent:
                            obs[target_aid] = env.reset_agent(target_aid)
                        break
                wins.append(ep_won)
                rets.append(ep_ret)
                kills_list.append(ep_kills)
                dmgs.append(ep_dmg)
                lens.append(ep_len)
                for m in MILESTONES:
                    if m in ep_unlocked:
                        milestone_hits[m] += 1

            per_agent[aid] = {
                "episodes": int(episodes_per_agent),
                "clears": int(sum(wins)),
                "clear_rate": float(np.mean(wins)),
                "mean_return": float(np.mean(rets)),
                "mean_kills": float(np.mean(kills_list)),
                "mean_damage_taken": float(np.mean(dmgs)),
                "mean_length": float(np.mean(lens)),
                "milestone_rates": {m: milestone_hits[m] / episodes_per_agent for m in MILESTONES},
            }
    finally:
        env.close()

    values = list(per_agent.values())
    return {
        "deterministic": bool(deterministic),
        "mean_clear_rate": float(np.mean([v["clear_rate"] for v in values])),
        "mean_return": float(np.mean([v["mean_return"] for v in values])),
        "mean_kills": float(np.mean([v["mean_kills"] for v in values])),
        "mean_damage_taken": float(np.mean([v["mean_damage_taken"] for v in values])),
        "mean_length": float(np.mean([v["mean_length"] for v in values])),
        "milestone_rates": {
            m: float(np.mean([v["milestone_rates"][m] for v in values])) for m in MILESTONES
        },
        "per_agent": per_agent,
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    env_factory: Callable[[], Any],
    *,
    episodes_per_agent: int = 64,
    hidden_size: int = 128,
    eval_seed: int = 0,
    split: str = "dev",
) -> Dict[str, Any]:
    """Evaluate a checkpoint with stochastic as primary and greedy as secondary."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stochastic = _evaluate_mode(
        ckpt,
        env_factory,
        episodes_per_agent=episodes_per_agent,
        hidden_size=hidden_size,
        deterministic=False,
        eval_seed=eval_seed,
    )
    greedy = _evaluate_mode(
        ckpt,
        env_factory,
        episodes_per_agent=episodes_per_agent,
        hidden_size=hidden_size,
        deterministic=True,
        eval_seed=eval_seed,
    )
    return {
        "schema": SCHEMA,
        "checkpoint": str(ckpt_path),
        "step": int(ckpt.get("step", 0)),
        "split": split,
        "primary_mode": "stochastic",
        "secondary_mode": "greedy",
        "stochastic": stochastic,
        "greedy": greedy,
    }


def compare_paired(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Dict[str, float]:
    """Paired seed difference (a - b) with bootstrap 95% CI and exact sign-flip permutation p."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape or xa.size == 0:
        raise ValueError("Paired comparison requires non-empty sequences of equal length")
    diffs = xa - xb
    mean_diff = float(diffs.mean())
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(10_000, diffs.size), replace=True).mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    # Exact sign-flip permutation test for small n (e.g. n <= 12)
    if diffs.size <= 12:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=diffs.size)))
        perm_means = np.abs((signs * diffs).mean(axis=1))
        p_val = float(np.mean(perm_means >= abs(mean_diff) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(20_000, diffs.size))
        perm_means = np.abs((signs * diffs).mean(axis=1))
        p_val = float(np.mean(perm_means >= abs(mean_diff) - 1e-12))
    return {"difference": mean_diff, "low": float(low), "high": float(high), "p": p_val}


def aggregate_study(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate evaluated arm/seed records into matched-seed comparisons and budget summaries."""
    by_arm: Dict[str, Dict[int, Mapping[str, Any]]] = {}
    for rec in records:
        by_arm.setdefault(str(rec["arm"]), {})[int(rec["seed"])] = rec

    summary: Dict[str, Any] = {"schema": SCHEMA, "arms": {}, "comparisons": {"stochastic": {}, "greedy": {}}}
    for arm, seed_map in sorted(by_arm.items()):
        seeds = sorted(seed_map)
        summary["arms"][arm] = {
            "seeds": seeds,
            "primary_stochastic_clear_rates": [seed_map[s]["evaluation"]["stochastic"]["mean_clear_rate"] for s in seeds],
            "primary_stochastic_mean_clear_rate": float(
                np.mean([seed_map[s]["evaluation"]["stochastic"]["mean_clear_rate"] for s in seeds])
            ),
            "secondary_greedy_clear_rates": [seed_map[s]["evaluation"]["greedy"]["mean_clear_rate"] for s in seeds],
            "secondary_greedy_mean_clear_rate": float(
                np.mean([seed_map[s]["evaluation"]["greedy"]["mean_clear_rate"] for s in seeds])
            ),
            "actual_env_transitions": [seed_map[s]["budget"]["actual_env_transitions"] for s in seeds],
            "total_imitation_updates": [seed_map[s]["budget"]["total_imitation_updates"] for s in seeds],
        }

    for mode_key in ("stochastic", "greedy"):
        for arm_a, arm_b in COMPARISONS:
            if arm_a not in by_arm or arm_b not in by_arm:
                continue
            shared_seeds = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
            if not shared_seeds:
                continue
            vals_a = [by_arm[arm_a][s]["evaluation"][mode_key]["mean_clear_rate"] for s in shared_seeds]
            vals_b = [by_arm[arm_b][s]["evaluation"][mode_key]["mean_clear_rate"] for s in shared_seeds]
            summary["comparisons"][mode_key][f"{arm_a}_minus_{arm_b}"] = {
                "matched_seeds": shared_seeds,
                **compare_paired(vals_a, vals_b),
            }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Print/write the frozen study protocol without launching training.")
    plan.add_argument("--mode", default="ranged")
    plan.add_argument("--arms", default=",".join(ARMS.keys()))
    plan.add_argument("--seeds", default="0,1,2")
    plan.add_argument("--steps", type=int, default=100_000)
    plan.add_argument("--n-agents", type=int, default=4)
    plan.add_argument("--horizon", type=int, default=1024)
    plan.add_argument("--hidden", type=int, default=128)
    plan.add_argument("--meeting-interval", type=int, default=2000)
    plan.add_argument("--eval-episodes", type=int, default=64)
    plan.add_argument("--out", type=Path, default=None)

    train = sub.add_parser("train", help="Launch one matched-seed (arm, seed) training run.")
    train.add_argument("--arm", choices=list(ARMS), required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--mode", default="ranged")
    train.add_argument("--steps", type=int, default=100_000)
    train.add_argument("--n-agents", type=int, default=4)
    train.add_argument("--horizon", type=int, default=1024)
    train.add_argument("--hidden", type=int, default=128)
    train.add_argument("--meeting-interval", type=int, default=2000)
    train.add_argument("--checkpoint-interval", type=int, default=25_000)
    train.add_argument("--dry-run", action="store_true", help="Print command without executing.")

    ev = sub.add_parser("evaluate", help="Evaluate a trained run (primary=stochastic, secondary=greedy).")
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--arm", choices=list(ARMS), required=True)
    ev.add_argument("--seed", type=int, required=True)
    ev.add_argument("--mode", default="ranged")
    ev.add_argument("--split", choices=("dev", "test"), default="dev")
    ev.add_argument("--unlock-test", action="store_true")
    ev.add_argument("--n-agents", type=int, default=4)
    ev.add_argument("--hidden", type=int, default=128)
    ev.add_argument("--eval-episodes", type=int, default=64)
    ev.add_argument("--metrics-parquet", type=Path, default=None)
    ev.add_argument("--out", type=Path, required=True)

    rep = sub.add_parser("report", help="Aggregate per-run evaluation JSON files into matched-seed summary.")
    rep.add_argument("inputs", nargs="+", type=Path)
    rep.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        proto = build_protocol(
            mode=args.mode,
            arms=parse_arms(args.arms),
            seeds=parse_seeds(args.seeds),
            steps_per_agent=args.steps,
            n_agents=args.n_agents,
            horizon=args.horizon,
            hidden_size=args.hidden,
            meeting_interval=args.meeting_interval,
            eval_episodes=args.eval_episodes,
        )
        text = json.dumps(proto, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.command == "train":
        cmd = build_train_command(
            arm=args.arm,
            seed=args.seed,
            steps_per_agent=args.steps,
            mode=args.mode,
            n_agents=args.n_agents,
            horizon=args.horizon,
            hidden_size=args.hidden,
            meeting_interval=args.meeting_interval,
            checkpoint_interval=args.checkpoint_interval,
        )
        if args.dry_run:
            print(" ".join(cmd))
            return 0
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
        subprocess.run(cmd, check=True, env=env)
        return 0

    if args.command == "evaluate":
        if args.split == "test" and not args.unlock_test:
            raise SystemExit("Refusing to evaluate locked test split without --unlock-test")
        ckpts = sorted(args.run_dir.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if not ckpts:
            raise SystemExit(f"No checkpoint_*.pt found in {args.run_dir}")
        from envs.isaac_rl.wrapper import IsaacRLWrapper

        evaluation = evaluate_checkpoint(
            ckpts[-1],
            lambda: IsaacRLWrapper(
                n_agents=1,
                mode=args.mode,
                split=args.split,
                allow_bombs=False,
                max_steps=512,
                seed=0,
            ),
            episodes_per_agent=args.eval_episodes,
            hidden_size=args.hidden,
            split=args.split,
        )
        budget = audit_training_budget(
            run_dir=args.run_dir,
            n_agents=args.n_agents,
            metrics_parquet=args.metrics_parquet,
        )
        payload = {
            "schema": SCHEMA,
            "arm": args.arm,
            "seed": args.seed,
            "mode": args.mode,
            "budget": budget,
            "evaluation": evaluation,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "report":
        records = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        summary = aggregate_study(records)
        text = json.dumps(summary, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        print(text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
