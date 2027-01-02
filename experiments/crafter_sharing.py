"""Does sharing help in Crafter? Trains four agents one of three ways, and compares the runs.

- sharing: agents copy the best-rated steps of everyone's experience
- own: the same number of extra updates, with steps picked the same way, from an agent's own experience only
- none: no extra updates
- trust: as sharing, but with earned trust, so that an agent copies one peer at a time, who does better than it does
- gate: as sharing, but an agent copies a peer only at an achievement where that peer is ahead (core_marl/gate.py)
- sure: as gate, but a peer must have a clearly higher rate, so that one lucky success doesn't count

    python experiments/crafter_sharing.py train --group sharing --seed 0 --steps 1000000
    python experiments/crafter_sharing.py score checkpoints --steps 1000000 --out results/crafter_sharing.json
    python experiments/crafter_sharing.py explain checkpoints --steps 1000000

``.github/workflows/crafter.yml`` trains every group and seed on GitHub's machines.

The main measure, chosen before the first run, is Crafter's score over every episode of the whole
run, all four agents together. The main comparison is sharing against own.
The trust group was added after those results. Its main comparison, also chosen before its first
run, is trust against own. The gate group came last. Its main comparison, chosen before its first run
and before any trust result was in, is gate against the own runs made alongside trust.
The sure group was added after the gate had done worse than own, to test why. Its main comparison, chosen
before its first run, is sure against those same own runs. The second is sure against gate.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.episodes import crafter_score, read_episodes  # noqa: E402

GROUPS = {"sharing": ["run.copy_from=everyone", "mediator.earned_trust=false"], "own": ["run.copy_from=self"], "none": ["run.openness=0"],
          "trust": ["mediator.earned_trust=true"],
          "gate": ["mediator.skill_gate=true"],
          "sure": ["mediator.skill_gate=true", "mediator.gate_first_success=false"]}
COMPARISONS = [("sharing", "own"), ("sharing", "none"), ("own", "none"), ("trust", "own"), ("trust", "sharing"),
               ("gate", "own"), ("gate", "trust"), ("gate", "sharing"),
               ("sure", "own"), ("sure", "gate"), ("sure", "trust")]
ACHIEVEMENTS = (
    "collect_coal collect_diamond collect_drink collect_iron collect_sapling collect_stone collect_wood "
    "defeat_skeleton defeat_zombie eat_cow eat_plant make_iron_pickaxe make_iron_sword make_stone_pickaxe "
    "make_stone_sword make_wood_pickaxe make_wood_sword place_furnace place_plant place_stone place_table wake_up"
).split()


def measure(episodes: list, steps: int) -> dict:
    """Scores for the whole run, its first quarter and its last tenth, by the step an episode ended at."""
    parts = {"whole": (0, steps), "first_quarter": (0, steps // 4), "last_tenth": (steps - steps // 10, steps)}
    out = {}
    for name, (start, end) in parts.items():
        some = [e for e in episodes if start < e["step"] <= end]
        out[name] = {
            "episodes": len(some),
            "score": crafter_score(some, ACHIEVEMENTS),
            "return": float(np.mean([e["return"] for e in some])) if some else None,
            "unlocked": {a: sum(a in e["achievements"] for e in some) / max(1, len(some)) for a in ACHIEVEMENTS},
        }
    return out


def compare(a: list, b: list, seed: int = 0) -> dict:
    """Difference in means, with a 95% bootstrap interval and an exact two-sided permutation p value."""
    a, b = np.array(a, float), np.array(b, float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, (10_000, len(x))).mean(1) for x in (a, b)]
    low, high = np.percentile(means[0] - means[1], [2.5, 97.5])
    pool, diff = np.concatenate([a, b]), a.mean() - b.mean()
    others = []
    for chosen in itertools.combinations(range(len(pool)), len(a)):
        mask = np.zeros(len(pool), bool)
        mask[list(chosen)] = True
        others.append(abs(pool[mask].mean() - pool[~mask].mean()))
    return {"difference": diff, "low": low, "high": high, "p": float(np.mean(np.array(others) >= abs(diff) - 1e-12))}


def report(runs: dict, steps: int) -> str:
    lines = []
    for part, title in (("whole", "Whole run (main measure)"), ("first_quarter", "First quarter"), ("last_tenth", "Last 10%")):
        by = {g: {s: r[part]["score"] for s, r in sorted(runs[g].items())} for g in runs}
        lines += [f"**{title}, Crafter score**", "", "| Group | Each seed | Mean |", "|---|---|---|"]
        lines += [f"| {g} | {', '.join(f'{x:.2f}' for x in v.values())} | {np.mean(list(v.values())):.2f} |" for g, v in by.items()]
        lines += ["", "| Comparison | Difference | 95% interval | p |", "|---|---|---|---|"]
        for a, b in COMPARISONS:
            if a in by and b in by:
                c = compare(list(by[a].values()), list(by[b].values()))
                lines.append(f"| {a} minus {b} | {c['difference']:+.2f} | {c['low']:+.2f} to {c['high']:+.2f} | {c['p']:.3f} |")
        lines.append("")
    lines += ["**How often each achievement was unlocked in the last 10%**", "",
              "| Achievement | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for a in ACHIEVEMENTS:
        rates = [np.mean([r["last_tenth"]["unlocked"][a] for r in runs[g].values()]) for g in runs]
        lines.append(f"| {a.replace('_', ' ')} | " + " | ".join(f"{100 * x:.1f}%" for x in rates) + " |")
    return "\n".join(lines) + "\n"


def curve(episodes: list, steps: int, bins: int = 20) -> list:
    """Score, reward and length of the episodes that ended in each stretch of the run."""
    out = []
    for i in range(bins):
        some = [e for e in episodes if i * steps < e["step"] * bins <= (i + 1) * steps]
        out.append({"score": crafter_score(some, ACHIEVEMENTS), **{k: float(np.mean([e[k] for e in some])) for k in ("return", "length")}})
    return out


def look_inside(run: Path, steps: int, play: int = 1500) -> dict:
    """How alike the four agents of a finished run are, and how sure of their actions. Chosen after seeing the scores.

    Each agent plays ``play`` steps. Then all four say what they'd do on the same sample of everyone's screens.
    """
    import polars as pl
    import torch

    from envs.crafter.wrapper import IMAGE_SHAPE, CrafterWrapper, _encode
    from models.common import ImageNet
    torch.set_num_threads(1)
    torch.manual_seed(0)
    saved = torch.load(next(run.glob("checkpoint_*.pt")), map_location="cpu", weights_only=False)["agents"]
    actors = {}
    for aid, agent in saved.items():
        weights = {k.removeprefix("actor."): v for k, v in agent["model"].items() if k.startswith("actor.")}
        actors[aid] = ImageNet(IMAGE_SHAPE, weights["net.1.weight"].shape[0], 17)
        actors[aid].load_state_dict(weights)
    env = CrafterWrapper(num_agents=len(actors), seed=999, parallel=False)  # worlds that no run trained in
    env.reset()
    env.play_ahead(actors, play)
    screens = torch.stack([_encode(row[2][0]) for rows in env._played.values() for row in list(rows)[::10]])
    with torch.inference_mode():
        probs = torch.stack([actor(screens).softmax(-1) for actor in actors.values()])
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()
    pairs = [(probs[i] - probs[j]).abs().sum(-1).mean().item() / 2 for i, j in itertools.combinations(range(len(probs)), 2)]
    metrics = pl.read_parquet(run / "metrics_rank0.parquet")
    copying = [metrics[c].drop_nulls().drop_nans().to_numpy() for c in metrics.columns if c.endswith("_bc_loss")]
    trust = {c: [float(x.mean()) for x in np.array_split(metrics[c].drop_nulls().drop_nans().to_numpy(), 10)]
             for c in metrics.columns if c.endswith(("_trust", "_lessons", "_strength"))}
    meetings = len(metrics["gossip_factor"].drop_nulls().drop_nans()) if "gossip_factor" in metrics.columns else 0
    return {
        "trust": trust,
        # Share of the possible copying updates that were made. An agent skips them when it has nobody to copy
        "copied": sum(len(c) for c in copying) / (8 * meetings * len(actors)) if meetings else 0.0,
        "entropy": entropy,
        "disagreement": float(np.mean(pairs)),
        "copying_loss": [float(np.mean([part.mean() for part in parts])) for parts in zip(*(np.array_split(c, 4) for c in copying))],
        "curve": curve(read_episodes(run / "episodes.jsonl"), steps),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--group", choices=GROUPS, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--steps", type=int, default=1_000_000)
    score = sub.add_parser("score")
    score.add_argument("folder", type=Path, help="holds crafter-<group>-<seed>/episodes.jsonl")
    score.add_argument("--steps", type=int, default=1_000_000)
    score.add_argument("--out", type=Path)
    explain = sub.add_parser("explain")
    explain.add_argument("folder", type=Path, help="as for score, with each run's last checkpoint and metrics")
    explain.add_argument("--steps", type=int, default=1_000_000)
    explain.add_argument("--play", type=int, default=1500)
    explain.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.command == "train":
        command = [sys.executable, str(ROOT / "scripts" / "train.py"), "env=crafter", f"run_id=crafter-{args.group}-{args.seed}",
                   f"run.steps={args.steps}", f"run.seed={args.seed}", f"run.checkpoint_interval={max(1, args.steps // 4)}",
                   *GROUPS[args.group]]
        raise SystemExit(subprocess.run(command).returncode)

    if args.command == "explain":
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        folders = sorted(p.parent for p in args.folder.glob("crafter-*/episodes.jsonl"))
        with ProcessPoolExecutor(4) as pool:
            found = dict(zip((f.name for f in folders), pool.map(partial(look_inside, steps=args.steps, play=args.play), folders)))
        text = json.dumps(found)
        print(text)
        if args.out:
            args.out.write_text(text + "\n")
        return

    runs: dict = {}
    for group in GROUPS:
        for path in sorted(args.folder.glob(f"crafter-{group}-*/episodes.jsonl")):
            runs.setdefault(group, {})[int(path.parent.name.split("-")[-1])] = measure(read_episodes(path), args.steps)
    print(report(runs, args.steps))
    if args.out:
        args.out.write_text(json.dumps({"steps": args.steps, "runs": runs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
