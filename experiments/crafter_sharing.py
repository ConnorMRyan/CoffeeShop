"""Does sharing help in Crafter? Trains four agents one of three ways, and compares the runs.

- sharing: agents copy the best-rated steps of everyone's experience
- own: the same number of extra updates, with steps picked the same way, from an agent's own experience only
- none: no extra updates

    python experiments/crafter_sharing.py train --group sharing --seed 0 --steps 1000000
    python experiments/crafter_sharing.py score checkpoints --steps 1000000 --out results/crafter_sharing.json

``.github/workflows/crafter.yml`` trains every group and seed on GitHub's machines.

The main measure, chosen before the first run, is Crafter's score over every episode of the whole
run, all four agents together. The main comparison is sharing against own.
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

GROUPS = {"sharing": ["run.copy_from=everyone"], "own": ["run.copy_from=self"], "none": ["run.openness=0"]}
COMPARISONS = [("sharing", "own"), ("sharing", "none"), ("own", "none")]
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
    args = parser.parse_args()

    if args.command == "train":
        command = [sys.executable, str(ROOT / "scripts" / "train.py"), "env=crafter", f"run_id=crafter-{args.group}-{args.seed}",
                   f"run.steps={args.steps}", f"run.seed={args.seed}", f"run.checkpoint_interval={max(1, args.steps // 4)}",
                   *GROUPS[args.group]]
        raise SystemExit(subprocess.run(command).returncode)

    runs: dict = {}
    for group in GROUPS:
        for path in sorted(args.folder.glob(f"crafter-{group}-*/episodes.jsonl")):
            runs.setdefault(group, {})[int(path.parent.name.split("-")[-1])] = measure(read_episodes(path), args.steps)
    print(report(runs, args.steps))
    if args.out:
        args.out.write_text(json.dumps({"steps": args.steps, "runs": runs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
