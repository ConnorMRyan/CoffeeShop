"""Matched-seed social-learning study harness for CoffeeShop on Isaac-RL.

Compares five matched-budget arms on identical training seeds and environment
step budgets (without modifying rewards or simulator mechanics):

- ``none``:  independent PPO, no imitation updates (``run.openness=0``)
- ``self``:  self-copy control (``run.copy_from=self``, ``run.openness=0.2``)
- ``fixed``: fixed-openness sharing from everyone (``run.copy_from=everyone``, ``mediator.earned_trust=false``)
- ``trust``: earned trust teacher selection (``mediator.earned_trust=true``)
- ``gate``:  skill-gated sharing with the first-success rule enabled

The separate dev-only ``--arms gate,sure`` follow-up tests the same gate with
``mediator.gate_first_success=false``. It reruns gate in the same frozen
protocol rather than comparing a new run to the original five-arm pilot.

Primary evaluation is stochastic (matching CoffeeShop's training/evaluation
default) on the held-out ``dev`` split; greedy (deterministic) evaluation is
recorded alongside as secondary. The ``test`` split remains locked unless
explicitly unlocked once the study protocol is frozen.

Usage:
    # Freeze / inspect the protocol without launching training:
    python experiments/isaac_sharing.py plan --out results/isaac_sharing_protocol.json

    # Train one (arm, seed) run:
    python experiments/isaac_sharing.py train --protocol results/isaac_sharing_protocol.json --arm gate --seed 0

    # Evaluate a trained run on held-out dev (primary=stochastic, secondary=greedy):
    python experiments/isaac_sharing.py evaluate --protocol results/isaac_sharing_protocol.json \
        --run-dir checkpoints/isaac-ranged-gate-s0 --arm gate --seed 0 --out results/gate-s0.json

    # Aggregate matched-seed results and budget/imitation audit:
    python experiments/isaac_sharing.py report --protocol results/isaac_sharing_protocol.json \
        results/*-s?.json --out results/isaac_sharing.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SCHEMA = "coffeeshop-isaac-sharing-v2"
DEFAULT_OPENNESS = 0.2
DEFAULT_IMITATION_STEPS = 8

ARMS: Dict[str, List[str]] = {
    "none": ["run.openness=0", "mediator.earned_trust=false"],
    "self": ["run.copy_from=self", f"run.openness={DEFAULT_OPENNESS}"],
    # Earned trust would otherwise be on by default here, which would make this the trust arm
    "fixed": ["run.copy_from=everyone", f"run.openness={DEFAULT_OPENNESS}", "mediator.earned_trust=false"],
    "trust": [
        "run.copy_from=everyone",
        f"run.openness={DEFAULT_OPENNESS}",
        "mediator.earned_trust=true",
    ],
    "gate": [
        "run.copy_from=everyone",
        f"run.openness={DEFAULT_OPENNESS}",
        "mediator.skill_gate=true",
        "mediator.earned_trust=false",
        "mediator.gate_first_success=true",
    ],
}

GATE_SURE_ARMS = ("gate", "sure")
# Keep the original five-arm default and its test-unlock eligibility intact.
ALL_ARMS = {**ARMS, "sure": [o if o != "mediator.gate_first_success=true"
                            else "mediator.gate_first_success=false" for o in ARMS["gate"]]}

COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("sure", "gate"),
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


TELEMETRY_KEYS = (
    "imitation_updates_by_skill", "teacher_updates_by_pair", "gate_lessons_by_skill",
    "gate_teacher_skill_updates", "training_skill_eligibility",
)


class StudyTelemetry:
    """Observational counters for single-room audited studies; no learner or RNG calls."""

    def __init__(self, agent_ids):
        self.agent_ids = tuple(agent_ids)
        self.current = dict.fromkeys(self.agent_ids)
        self.unlocked = {aid: set() for aid in self.agent_ids}
        self.eligible = dict.fromkeys(MILESTONES, 0)
        self.hits = dict.fromkeys(MILESTONES, 0)
        self.episodes = 0
        self.by_skill = {}
        self.by_pair = {}
        self.lessons = {}
        self.joint = {}

    @staticmethod
    def _increment(counter, key):
        counter[key] = counter.get(key, 0) + 1

    def observe(self, done, infos):
        for aid in self.agent_ids:
            info = infos[aid]
            opportunity = episode_opportunity(info)
            if self.current[aid] is not None and self.current[aid] != opportunity:
                raise ValueError("Training opportunity changed within episode")
            self.current[aid] = opportunity
            self.unlocked[aid].update(info.get("unlocked", ()))
            if done[aid]:
                self.unlocked[aid].update(info.get("achievements", ()))
                eligible = opportunity[1]
                if not self.unlocked[aid] <= eligible:
                    raise ValueError("Training milestone unlocked without opportunity")
                self.episodes += 1
                for skill in MILESTONES:
                    self.eligible[skill] += int(skill in eligible)
                    self.hits[skill] += int(skill in self.unlocked[aid])
                self.current[aid] = None
                self.unlocked[aid].clear()

    def observe_plan(self, plan):
        for _, skill, _ in plan:
            self._increment(self.lessons, skill)

    def observe_imitation(self, learner, teacher, skill, gated):
        pair = f"{learner}<-{teacher if teacher is not None else 'everyone'}"
        self._increment(self.by_skill, skill)
        self._increment(self.by_pair, pair)
        if gated:
            self._increment(self.joint, f"{pair}@{skill}")

    def summary(self):
        return {
            "imitation_updates_by_skill": dict(sorted(self.by_skill.items())),
            "teacher_updates_by_pair": dict(sorted(self.by_pair.items())),
            "gate_lessons_by_skill": dict(sorted(self.lessons.items())),
            "gate_teacher_skill_updates": dict(sorted(self.joint.items())),
            "training_skill_eligibility": {
                "episodes_observed": self.episodes,
                "eligible_episodes": dict(self.eligible),
                "unlocked_episodes": dict(self.hits),
                "conditional_rates": {k: self.hits[k] / n if n else None for k, n in self.eligible.items()},
            },
        }


def validate_training_telemetry(artifact, updates, budget, *, gated, required=False):
    """Reject malformed counters rather than accepting merely present telemetry."""
    present = set(TELEMETRY_KEYS) & artifact.keys()
    if not present and not required:
        return {}
    if present != set(TELEMETRY_KEYS):
        raise ValueError("Incomplete training telemetry")
    skills = set(MILESTONES) | {"return"}
    ids = set(updates)
    pairs = {f"{learner}<-{teacher}" for learner in ids for teacher in ids | {"everyone"}}

    def counts(key, allowed):
        values = artifact[key]
        if not isinstance(values, dict) or not set(values) <= allowed or any(
                type(v) is not int or v < 0 for v in values.values()):
            raise ValueError(f"Invalid training telemetry: {key}")
        return values

    by_skill = counts("imitation_updates_by_skill", skills)
    by_pair = counts("teacher_updates_by_pair", pairs)
    lessons = counts("gate_lessons_by_skill", skills)
    joint = counts("gate_teacher_skill_updates", {f"{p}@{s}" for p in pairs for s in skills})
    total = sum(updates.values())
    if sum(by_skill.values()) != total or sum(by_pair.values()) != total:
        raise ValueError("Training telemetry imitation totals mismatch")
    for aid in ids:
        if sum(v for k, v in by_pair.items() if k.split("<-")[0] == aid) != updates[aid]:
            raise ValueError("Training telemetry learner totals mismatch")
    if gated:
        if (any(p.split("<-")[1] in ("everyone", p.split("<-")[0]) for p in by_pair) or
                sum(joint.values()) != total or
                any(sum(v for k, v in joint.items() if k.rsplit("@", 1)[0] == p) != by_pair.get(p, 0)
                    for p in pairs) or
                any(sum(v for k, v in joint.items() if k.rsplit("@", 1)[1] == s) != by_skill.get(s, 0)
                    for s in skills) or
                any(v and not lessons.get(s, 0) for s, v in by_skill.items())):
            raise ValueError("Training telemetry gate teacher/skill totals mismatch")
    elif lessons or joint:
        raise ValueError("Training telemetry gate counters found in ungated arm")
    op = artifact["training_skill_eligibility"]
    n = op["episodes_observed"]
    if type(n) is not int or n != sum(budget["episodes_completed"].values()):
        raise ValueError("Training telemetry episode count mismatch")
    el, hits, rates = (op[k] for k in ("eligible_episodes", "unlocked_episodes", "conditional_rates"))
    if any(set(x) != set(MILESTONES) for x in (el, hits, rates)):
        raise ValueError("Training telemetry missing skills")
    if any(type(el[k]) is not int or type(hits[k]) is not int or not 0 <= hits[k] <= el[k] <= n
           or rates[k] != (hits[k] / el[k] if el[k] else None) for k in MILESTONES):
        raise ValueError("Training telemetry opportunity counts mismatch")
    return {key: artifact[key] for key in TELEMETRY_KEYS}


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
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}; expected subset of {list(ALL_ARMS)}")
    if len(arms) != len(set(arms)):
        raise ValueError("Duplicate arms")
    return arms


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
    if mode not in ("ranged", "aim") or not selected_arms or not seeds:
        raise ValueError("Study requires a single-room ranged/aim bank and nonempty arms/seeds")
    if len(set(selected_arms)) != len(selected_arms) or len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate arms/seeds")
    if any(a not in ALL_ARMS for a in selected_arms):
        raise ValueError("Unknown study arm")
    followup = set(selected_arms) == set(GATE_SURE_ARMS)
    if "sure" in selected_arms and not followup:
        raise ValueError("sure requires the separate matched gate,sure protocol")
    if min(steps_per_agent, n_agents, horizon, hidden_size, meeting_interval,
           max_steps, eval_episodes) < 1 or imitation_steps < 0:
        raise ValueError("Invalid study budget")
    matched_defaults = (mode == "ranged" and tuple(seeds) == (0, 1, 2)
            and steps_per_agent == 100_000 and n_agents == 4 and horizon == 1024
            and hidden_size == 128 and meeting_interval == 2000
            and imitation_steps == DEFAULT_IMITATION_STEPS and max_steps == 512
            and not allow_bombs and eval_episodes == 64)
    full = matched_defaults and tuple(selected_arms) == tuple(ARMS)
    design = "full" if full else "gate_sure_dev" if matched_defaults and followup else "development_only"
    return {
        "schema": SCHEMA,
        "status": "frozen",
        "study_design": design,
        "config_hashes": config_hashes(),
        "runtime_fingerprint": runtime_fingerprint(),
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
            "batched": True,
        },
        "budget": {
            "steps_per_agent": int(steps_per_agent),
            "total_population_transitions": int(steps_per_agent) * int(n_agents),
            "total_study_transitions": int(steps_per_agent) * int(n_agents) * len(selected_arms) * len(seeds),
            "checkpoint_interval": min(25_000, int(steps_per_agent)),
            "untrained_tail_steps_per_agent": int(steps_per_agent) % int(horizon),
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
        "arms": {arm: list(ALL_ARMS[arm]) for arm in selected_arms},
        "seeds": [int(s) for s in seeds],
        "evaluation": {
            "primary": "stochastic",
            "secondary": "greedy",
            "episodes_per_agent": int(eval_episodes),
            "seed": 0,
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
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {list(ALL_ARMS)}")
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
        "++env.batched=true",
        "++env.shared_reward=false",
        "dist=false",
        "gcs.bucket=null",
        "run.resume_checkpoint=null",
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
        *ALL_ARMS[arm],
    ]
    if hydra_dir is not None:
        cmd.append(f"hydra.run.dir={hydra_dir}")
    return cmd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hashes() -> Dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted((ROOT / "conf").rglob("*.yaml"))}


def runtime_fingerprint() -> dict:
    # Configuration alone cannot pin a different simulator, dependency set or
    # learner implementation. Hash actual Python code and record versions.
    roots = ("agents", "models", "core_marl", "envs", "utils", "scripts")
    paths = [p for name in roots for p in (ROOT / name).rglob("*.py")]
    paths.extend((ROOT / "experiments" / "isaac_sharing.py", ROOT / "pyproject.toml"))
    local = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths) if p.is_file()}
    spec = importlib.util.find_spec("isaac_rl")
    isaac = None
    if spec is not None and spec.submodule_search_locations:
        root = Path(next(iter(spec.submodule_search_locations)))
        hashes = {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*.py"))}
        commit = None
        if (root.parent / ".git").exists():
            try:
                commit = subprocess.check_output(
                    ["git", "-C", str(root.parent), "rev-parse", "HEAD"], text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                pass
        isaac = {"source_sha256": hashes, "git_commit": commit}
    versions = {}
    for name in ("coffeeshop-marl", "isaac-reference-rl", "torch", "jax", "jaxlib",
                 "numpy", "hydra-core", "omegaconf", "tensordict", "gymnasium", "polars", "einops"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"coffeeshop_source_sha256": local, "isaac": isaac, "dependencies": versions,
            "python": sys.version.split()[0]}


def read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def load_protocol(path: Path) -> tuple[dict, str]:
    proto = read_json(path)
    if proto.get("schema") != SCHEMA or proto.get("status") != "frozen":
        raise ValueError("Frozen protocol required")
    e, b, m, v = (proto[k] for k in ("environment", "budget", "model", "evaluation"))
    expected = build_protocol(mode=e["mode"], arms=list(proto["arms"]), seeds=proto["seeds"],
                              steps_per_agent=b["steps_per_agent"], n_agents=e["n_agents"],
                              horizon=b["horizon"], hidden_size=m["agent_hidden"],
                              meeting_interval=b["meeting_interval"],
                              imitation_steps=b["imitation_steps_per_meeting"],
                              max_steps=e["max_steps"], allow_bombs=e["allow_bombs"],
                              eval_episodes=v["episodes_per_agent"])
    if proto != expected:
        raise ValueError("Protocol does not match frozen config/arms/budget; do not modify or switch source")
    return proto, sha256(path)


def require_arm_seed(proto: dict, arm: str, seed: int) -> None:
    if arm not in proto["arms"] or seed not in proto["seeds"]:
        raise ValueError("Arm/seed not in frozen protocol")


def protocol_run_id(proto: dict, arm: str, seed: int) -> str:
    """Follow-up outputs cannot collide with an original pilot run ID."""
    require_arm_seed(proto, arm, seed)
    prefix = "isaac-gate-sure" if "sure" in proto["arms"] else "isaac"
    return run_id_for(proto["environment"]["mode"], arm, seed, prefix=prefix)


def protocol_command(proto: dict, digest: str, arm: str, seed: int) -> list[str]:
    require_arm_seed(proto, arm, seed)
    e, b, m = (proto[k] for k in ("environment", "budget", "model"))
    cmd = build_train_command(arm=arm, seed=seed, steps_per_agent=b["steps_per_agent"],
                              mode=e["mode"], n_agents=e["n_agents"], horizon=b["horizon"],
                              hidden_size=m["agent_hidden"], meeting_interval=b["meeting_interval"],
                              imitation_steps=b["imitation_steps_per_meeting"],
                              checkpoint_interval=b["checkpoint_interval"], max_steps=e["max_steps"],
                              allow_bombs=e["allow_bombs"], run_id=protocol_run_id(proto, arm, seed))
    return [*cmd, "++run.study_audit=true", f"++run.study_protocol_sha={digest}",
            f"++run.study_arm={arm}"]


def expected_config(proto: dict, digest: str, arm: str, seed: int) -> dict:
    # Use the actual Hydra composition semantics (including numeric types,
    # defaults and group overrides), independently of the training process.
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    overrides = protocol_command(proto, digest, arm, seed)[2:]
    with initialize_config_dir(version_base=None, config_dir=str((ROOT / "conf").resolve())):
        config = compose(config_name="config", overrides=overrides)
    return OmegaConf.to_container(config, resolve=True)


def _check_config(cfg: dict, proto: dict, digest: str, arm: str, seed: int) -> None:
    expected = expected_config(proto, digest, arm, seed)
    if cfg != expected:
        different = sorted(k for k in set(cfg) | set(expected) if cfg.get(k) != expected.get(k))
        raise ValueError(f"Resolved config mismatch: {different}")


def audit_training_budget(
    *, run_dir: Path, n_agents: int, metrics_parquet: Path | None = None,
    expected_steps_per_agent: int | None = None, proto: dict | None = None,
    digest: str | None = None, arm: str | None = None, seed: int | None = None,
) -> Dict[str, Any]:
    """Require completed wrapper/optimizer instrumentation; never infer from checkpoints."""
    if metrics_parquet is not None:
        raise ValueError("Parquet is not authoritative for study BC updates")
    artifact_path = run_dir / "study_audit.json"
    if not artifact_path.is_file():
        raise ValueError("Verified complete training audit missing")
    a = read_json(artifact_path)
    if a.get("schema") != "coffeeshop-study-training-v1" or a.get("complete") is not True:
        raise ValueError("Incomplete training audit")
    if a.get("actual_batched") is not True or a.get("actual_shared_reward") is not False:
        raise ValueError("Actual environment mode does not match study")
    if expected_steps_per_agent is None:
        raise ValueError("Frozen step budget required")
    ids = {f"agent_{i}" for i in range(n_agents)}
    expected = dict.fromkeys(ids, expected_steps_per_agent)
    budget = a["wrapper_budget"]
    if budget["agent_env_steps"] != expected or budget["total_env_steps"] != sum(expected.values()):
        raise ValueError("Actual wrapper counters differ from expected budget")
    updates, zero = a["imitation_updates_by_agent"], a["zero_lr_imitation_updates_by_agent"]
    if any(set(x) != ids or any(type(v) is not int or v < 0 for v in x.values()) for x in (updates, zero)):
        raise ValueError("Invalid imitation counters")
    checkpoint = run_dir / f"checkpoint_{expected_steps_per_agent}.pt"
    if a["checkpoint"] != checkpoint.name or not checkpoint.is_file() or a["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Verified final checkpoint missing or changed")
    if proto is not None:
        require_arm_seed(proto, arm, seed)
        if (a["protocol_sha256"], a["arm"], a["seed"]) != (digest, arm, seed):
            raise ValueError("Training identity does not match protocol")
        if budget["mode"] != proto["environment"]["mode"] or budget["split"] != "train":
            raise ValueError("Actual wrapper task mismatch")
        _check_config(a["config"], proto, digest, arm, seed)
        if a.get("runtime_fingerprint") != proto["runtime_fingerprint"]:
            raise ValueError("Actual training runtime/source fingerprint differs from frozen protocol")
        b = proto["budget"]
        if a["meetings"] != b["steps_per_agent"] // b["meeting_interval"]:
            raise ValueError("Meeting count mismatch")
        cap = b["max_possible_imitation_updates_per_agent"] if arm != "none" else 0
        if any(updates[k] + zero[k] > cap for k in ids):
            raise ValueError("Imitation budget exceeded")
    telemetry = validate_training_telemetry(
        a, updates, budget,
        gated=bool(a.get("config", {}).get("mediator", {}).get("skill_gate", False)),
        required=proto is not None and "sure" in proto["arms"],
    )
    return {
        **telemetry,
        "final_world_step": expected_steps_per_agent, "n_agents": n_agents,
        "actual_env_transitions": budget["total_env_steps"],
        "expected_env_transitions": sum(expected.values()),
        "agent_env_steps": budget["agent_env_steps"],
        "completed_episodes_by_agent": budget["episodes_completed"],
        "meetings_recorded": a["meetings"],
        "imitation_updates_by_agent": updates,
        "zero_lr_imitation_updates_by_agent": zero,
        "total_imitation_updates": sum(updates.values()),
        "checkpoint_sha256": a["checkpoint_sha256"],
        "training_audit_sha256": sha256(artifact_path),
    }


def episode_opportunity(info):
    if "initial_enemies" not in info or "opportunities" not in info:
        raise ValueError("Missing single-room opportunity metadata")
    count = info["initial_enemies"]
    if type(count) is not int or count < 0:
        raise ValueError("Invalid initial enemy count")
    eligible = frozenset(info["opportunities"])
    expected = set(MILESTONES) if count >= 2 else (set(MILESTONES) - {"multi_kill"} if count else set())
    if eligible != expected:
        raise ValueError("Invalid opportunity metadata")
    return count, eligible


def milestone_rates(hits, opportunities, episodes):
    if any(not 0 <= hits[m] <= opportunities[m] <= episodes for m in MILESTONES):
        raise ValueError("Invalid milestone denominators")
    return ({m: hits[m] / episodes for m in MILESTONES},
            {m: hits[m] / opportunities[m] if opportunities[m] else None for m in MILESTONES})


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
        for idx, aid in enumerate(sorted(ckpt["agents"])):
            saved = ckpt["agents"][aid]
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
            opportunities = dict.fromkeys(MILESTONES, 0)
            initial_enemies = []

            for ep in range(episodes_per_agent):
                ep_ret = ep_kills = ep_dmg = 0.0
                ep_len = 0
                ep_won = False
                ep_unlocked: set[str] = set()
                eligible = None
                count = None
                while True:
                    action = agent.act({target_aid: obs[target_aid]}, deterministic=deterministic)[target_aid]["action"]
                    obs, rew, term, trunc, info = env.step({target_aid: action})
                    a_info = info[target_aid]
                    current_count, current_eligible = episode_opportunity(a_info)
                    if eligible is not None and (eligible != current_eligible or count != current_count):
                        raise ValueError("Opportunity changed within episode")
                    eligible, count = current_eligible, current_count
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
                initial_enemies.append(count)
                for m in MILESTONES:
                    if m in ep_unlocked and m not in eligible:
                        raise ValueError("Milestone unlocked without opportunity")
                    opportunities[m] += int(m in eligible)
                    milestone_hits[m] += int(m in ep_unlocked)

            raw_rates, conditional_rates = milestone_rates(milestone_hits, opportunities, episodes_per_agent)
            per_agent[aid] = {
                "episodes": int(episodes_per_agent),
                "clears": int(sum(wins)),
                "clear_rate": float(np.mean(wins)),
                "mean_return": float(np.mean(rets)),
                "mean_kills": float(np.mean(kills_list)),
                "mean_damage_taken": float(np.mean(dmgs)),
                "mean_length": float(np.mean(lens)),
                "milestone_rates": raw_rates,
                "milestone_hits": milestone_hits, "opportunity_counts": opportunities,
                "conditional_milestone_rates": conditional_rates,
                "initial_enemy_counts": initial_enemies,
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
        "conditional_milestone_rates": {
            m: (sum(v["milestone_hits"][m] for v in values) / sum(v["opportunity_counts"][m] for v in values)
                if sum(v["opportunity_counts"][m] for v in values) else None) for m in MILESTONES
        },
        "opportunity_counts": {m: sum(v["opportunity_counts"][m] for v in values) for m in MILESTONES},
        "milestone_hits": {m: sum(v["milestone_hits"][m] for v in values) for m in MILESTONES},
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
        "checkpoint_sha256": sha256(ckpt_path),
        "eval_seed": eval_seed,
        "episodes_per_agent": episodes_per_agent,
        "hidden_size": hidden_size,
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
        arm, seed = str(rec["arm"]), int(rec["seed"])
        if seed in by_arm.get(arm, {}):
            raise ValueError("Duplicate arm/seed result")
        by_arm.setdefault(arm, {})[seed] = rec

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
            "milestone_rates_by_seed": {
                mode: [seed_map[s]["evaluation"][mode].get("milestone_rates") for s in seeds]
                for mode in ("stochastic", "greedy")
            },
            "conditional_milestone_rates_by_seed": {
                mode: [seed_map[s]["evaluation"][mode].get("conditional_milestone_rates") for s in seeds]
                for mode in ("stochastic", "greedy")
            },
        }

    for arm, seed_map in by_arm.items():
        for key in TELEMETRY_KEYS:
            if all(key in rec["budget"] for rec in seed_map.values()):
                summary["arms"][arm][key] = [rec["budget"][key] for _, rec in sorted(seed_map.items())]
    if "sure" in by_arm:
        # Preserve per-seed/agent diagnostics so later analysis need not infer
        # behavior from the population clearance average. These are secondary,
        # descriptive endpoints, with training seed as the unit of comparison.
        for arm, seed_map in by_arm.items():
            summary["arms"][arm]["diagnostics_by_seed"] = [
                {
                    "seed": seed,
                    "imitation_updates_by_agent": rec["budget"]["imitation_updates_by_agent"],
                    "zero_lr_imitation_updates_by_agent": rec["budget"]["zero_lr_imitation_updates_by_agent"],
                    **{mode: {
                        "mean_damage_taken": rec["evaluation"][mode]["mean_damage_taken"],
                        "clean_clears": rec["evaluation"][mode]["milestone_hits"]["clean_clear"],
                        "per_agent_clears": {aid: a["clears"] for aid, a in
                                             rec["evaluation"][mode]["per_agent"].items()},
                        "per_agent_mean_damage_taken": {aid: a["mean_damage_taken"] for aid, a in
                                                        rec["evaluation"][mode]["per_agent"].items()},
                    } for mode in ("stochastic", "greedy")},
                } for seed, rec in sorted(seed_map.items())
            ]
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


def audit_for(run_dir, proto, digest, arm, seed):
    return audit_training_budget(run_dir=run_dir, n_agents=proto["environment"]["n_agents"],
                                 expected_steps_per_agent=proto["budget"]["steps_per_agent"],
                                 proto=proto, digest=digest, arm=arm, seed=seed)


def validate_record(rec, proto, digest):
    if rec["schema"] != SCHEMA or rec["protocol_sha256"] != digest or rec["mode"] != proto["environment"]["mode"]:
        raise ValueError("Evaluation record identity mismatch")
    arm, seed = rec["arm"], rec["seed"]
    require_arm_seed(proto, arm, seed)
    if rec["budget"] != audit_for(Path(rec["run_dir"]), proto, digest, arm, seed):
        raise ValueError("Evaluation budget no longer matches training audit")
    evaluation = rec["evaluation"]
    if evaluation["split"] == "test" and proto["study_design"] != "full":
        raise ValueError("Dev-only protocol cannot contain test results")
    if (evaluation["step"] != proto["budget"]["steps_per_agent"] or
            evaluation["split"] not in ("dev", "test") or
            evaluation["primary_mode"] != "stochastic" or evaluation["secondary_mode"] != "greedy"):
        raise ValueError("Evaluation protocol mismatch")
    n = proto["evaluation"]["episodes_per_agent"]
    if (evaluation["eval_seed"] != proto["evaluation"]["seed"] or
            evaluation["episodes_per_agent"] != n or
            evaluation["hidden_size"] != proto["model"]["agent_hidden"] or
            evaluation["checkpoint_sha256"] != rec["budget"]["checkpoint_sha256"]):
        raise ValueError("Evaluation config/checkpoint mismatch")
    ids = {f"agent_{i}" for i in range(proto["environment"]["n_agents"])}
    for mode, deterministic in (("stochastic", False), ("greedy", True)):
        result = evaluation[mode]
        if result["deterministic"] is not deterministic or set(result["per_agent"]) != ids:
            raise ValueError("Incomplete evaluation")
        for agent in result["per_agent"].values():
            if agent["episodes"] != n or len(agent["initial_enemy_counts"]) != n:
                raise ValueError("Wrong evaluation episode budget")
            raw, conditional = milestone_rates(agent["milestone_hits"], agent["opportunity_counts"], n)
            expected_multi = sum(type(c) is int and c >= 2 for c in agent["initial_enemy_counts"])
            expected_one = sum(type(c) is int and c >= 1 for c in agent["initial_enemy_counts"])
            if (any(type(c) is not int or c < 0 for c in agent["initial_enemy_counts"]) or
                    agent["opportunity_counts"] != {k: expected_multi if k == "multi_kill" else expected_one for k in MILESTONES} or
                    raw != agent["milestone_rates"] or conditional != agent["conditional_milestone_rates"]):
                raise ValueError("Evaluation opportunity metrics mismatch")
            if not 0 <= agent["clears"] <= n or agent["clear_rate"] != agent["clears"] / n:
                raise ValueError("Invalid clear counts")
        rows = list(result["per_agent"].values())
        if not math.isclose(result["mean_clear_rate"], sum(x["clear_rate"] for x in rows) / len(rows),
                            abs_tol=1e-12):
            raise ValueError("Population clear rate disagrees with raw counts")
        hits = {k: sum(x["milestone_hits"][k] for x in rows) for k in MILESTONES}
        opp = {k: sum(x["opportunity_counts"][k] for x in rows) for k in MILESTONES}
        raw, conditional = milestone_rates(hits, opp, n * len(rows))
        if (result["milestone_hits"] != hits or result["opportunity_counts"] != opp or
                result["conditional_milestone_rates"] != conditional or
                any(not math.isclose(result["milestone_rates"][k], raw[k], abs_tol=1e-12)
                    for k in MILESTONES)):
            raise ValueError("Population milestone rates disagree with raw counts")


def validate_records(records, proto, digest):
    expected = {(a, s) for a in proto["arms"] for s in proto["seeds"]}
    actual = [(r["arm"], r["seed"]) for r in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Study report requires all frozen arm/seed records exactly once")
    if len({r["evaluation"]["split"] for r in records}) != 1:
        raise ValueError("Cannot mix evaluation splits")
    for rec in records:
        validate_record(rec, proto, digest)
        canonical = Path(rec["run_dir"]) / f"study_eval_{rec['evaluation']['split']}.json"
        if read_json(canonical) != rec:
            raise ValueError("Evaluation record differs from frozen run artifact")


def validate_all_dev(parent, proto, digest):
    if proto["study_design"] != "full":
        raise ValueError("Development-only protocol cannot unlock test")
    records = [read_json(parent / protocol_run_id(proto, a, s) / "study_eval_dev.json")
               for a in proto["arms"] for s in proto["seeds"]]
    validate_records(records, proto, digest)
    if any(r["evaluation"]["split"] != "dev" for r in records):
        raise ValueError("Complete dev set required to unlock test")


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
    plan.add_argument("--max-steps", type=int, default=512)
    plan.add_argument("--imitation-steps", type=int, default=DEFAULT_IMITATION_STEPS)
    plan.add_argument("--out", type=Path, default=Path("results/isaac_sharing_protocol.json"))

    train = sub.add_parser("train", help="Launch one matched-seed (arm, seed) training run.")
    train.add_argument("--protocol", type=Path, required=True)
    train.add_argument("--arm", choices=list(ALL_ARMS), required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--mode", default=None)
    train.add_argument("--steps", type=int, default=None)
    train.add_argument("--n-agents", type=int, default=None)
    train.add_argument("--horizon", type=int, default=None)
    train.add_argument("--hidden", type=int, default=None)
    train.add_argument("--meeting-interval", type=int, default=None)
    train.add_argument("--checkpoint-interval", type=int, default=None)
    train.add_argument("--dry-run", action="store_true", help="Print command without executing.")

    ev = sub.add_parser("evaluate", help="Evaluate a trained run (primary=stochastic, secondary=greedy).")
    ev.add_argument("--protocol", type=Path, required=True)
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--arm", choices=list(ALL_ARMS), required=True)
    ev.add_argument("--seed", type=int, required=True)
    ev.add_argument("--mode", default=None)
    ev.add_argument("--split", choices=("dev", "test"), default="dev")
    ev.add_argument("--unlock-test", action="store_true")
    ev.add_argument("--n-agents", type=int, default=None)
    ev.add_argument("--hidden", type=int, default=None)
    ev.add_argument("--eval-episodes", type=int, default=None)
    ev.add_argument("--metrics-parquet", type=Path, default=None)
    ev.add_argument("--out", type=Path, required=True)

    rep = sub.add_parser("report", help="Aggregate per-run evaluation JSON files into matched-seed summary.")
    rep.add_argument("--protocol", type=Path, required=True)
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
            eval_episodes=args.eval_episodes, max_steps=args.max_steps, imitation_steps=args.imitation_steps,
        )
        text = json.dumps(proto, indent=2) + "\n"
        if args.out is not None:
            write_new(args.out, proto)
        print(text)
        return 0

    if args.command == "evaluate" and args.split == "test" and not args.unlock_test:
        raise SystemExit("Refusing to evaluate locked test split without --unlock-test")
    proto, digest = load_protocol(args.protocol)
    e, b, m, v = (proto[k] for k in ("environment", "budget", "model", "evaluation"))
    if args.command in ("train", "evaluate"):
        require_arm_seed(proto, args.arm, args.seed)
        expected_flags = {"mode": e["mode"], "n_agents": e["n_agents"], "hidden": m["agent_hidden"]}
        if args.command == "train":
            expected_flags.update(steps=b["steps_per_agent"], horizon=b["horizon"],
                                  meeting_interval=b["meeting_interval"], checkpoint_interval=b["checkpoint_interval"])
        else:
            expected_flags["eval_episodes"] = v["episodes_per_agent"]
        for key, want in expected_flags.items():
            if getattr(args, key, None) is not None and getattr(args, key) != want:
                raise ValueError(f"Override {key} conflicts with frozen protocol")
    if args.command == "train":
        cmd = protocol_command(proto, digest, args.arm, args.seed)
        run_dir = ROOT / "checkpoints" / protocol_run_id(proto, args.arm, args.seed)
        if run_dir.exists() or run_dir.is_symlink():
            raise FileExistsError(f"Study run directory exists; refusing automatic checkpoint reuse: {run_dir}")
        if args.dry_run:
            print(" ".join(cmd))
            return 0
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
        budget = audit_for(run_dir, proto, digest, args.arm, args.seed)
        print(json.dumps(budget, indent=2, allow_nan=False))
        return 0

    if args.command == "evaluate":
        if args.metrics_parquet is not None:
            raise ValueError("Study evaluation requires authoritative audit, not parquet")
        run_dir = args.run_dir.resolve()
        if args.split == "test":
            if not args.unlock_test:
                raise SystemExit("Refusing to evaluate locked test split without --unlock-test")
            # Require all dev evaluations in the frozen set before test access.
            validate_all_dev(run_dir.parent, proto, digest)
        if args.out.exists() or (run_dir / f"study_eval_{args.split}.json").exists():
            raise FileExistsError("Study evaluation already exists; refusing overwrite")
        budget = audit_for(run_dir, proto, digest, args.arm, args.seed)
        ckpt = run_dir / f"checkpoint_{b['steps_per_agent']}.pt"
        from envs.isaac_rl.wrapper import IsaacRLWrapper
        evaluation = evaluate_checkpoint(
            ckpt, lambda: IsaacRLWrapper(n_agents=1, mode=e["mode"], split=args.split,
                                         allow_bombs=e["allow_bombs"], max_steps=e["max_steps"],
                                         seed=v["seed"], batched=e["batched"]),
            episodes_per_agent=v["episodes_per_agent"], hidden_size=m["agent_hidden"],
            eval_seed=v["seed"], split=args.split)
        payload = {"schema": SCHEMA, "protocol_sha256": digest, "run_dir": str(run_dir),
                   "arm": args.arm, "seed": args.seed, "mode": e["mode"],
                   "budget": budget, "evaluation": evaluation}
        validate_record(payload, proto, digest)
        write_new(run_dir / f"study_eval_{args.split}.json", payload)
        if args.out.resolve() != (run_dir / f"study_eval_{args.split}.json").resolve():
            write_new(args.out, payload)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    if args.command == "report":
        records = [read_json(p) for p in args.inputs]
        validate_records(records, proto, digest)
        summary = aggregate_study(records)
        summary.update(protocol_sha256=digest, split=records[0]["evaluation"]["split"],
                       study_design=proto["study_design"])
        if args.out is not None:
            write_new(args.out, summary)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
