"""Does learned openness beat a fixed setting? The central claim of COFFEESHOP.MD.

Same sharing code throughout; only how each agent sets its openness differs.

- ``fixed-X``: openness X for everyone, all the time.
- ``paper``:   the learning rule of the original implementation (``core_marl.openness``):
               starts at 0.5, moves 0.01 logits a meeting, between 0.05 and 0.75.
- ``fast``:    the same, moving 10 times faster, so that it gets somewhere in runs this short.
- ``high``:    ``fast``, but starting at 0.9 and capped at 0.95, so that the cap and the
               start can't hold it back.
- ``paper-flat``, ``fast-flat``, ``high-flat``: fixed at the average openness the learning
               run with the same seed had. The level is the same, so any difference comes
               from *when* and *for whom* openness changed, which is what learning adds.

Added after seeing the first results, and run with ``--timed <out>``:

- ``fast-timed``, ``high-timed``: everyone follows the average openness, meeting by meeting,
               that the rule had in the undisturbed world (``clean``, or ``trap`` itself).
               It changes over time just as much, but can't react to anything.
- ``inverted`` and ``boast``: the two saboteurs, there from the start.

The default copying rate rose from 1e-3 to 4e-3 after the main test, which makes the same openness
four times as strong, so the comparison was repeated with ``--bc-lr 4e-3``.

Worlds: the needle maze (``poison_test.py``) without a saboteur, with agents that forget
everything halfway, and with two saboteurs that start halfway; and the 9x9 trap maze
(``picking_test.py``).

Decided before the runs: the main measure is success averaged over the whole run, as in the
Overcooked test, with success at the end as the second. The best fixed setting is chosen on
the first half of the seeds and compared on the second half.

    python experiments/openness_test.py --seeds 16 --out results/learned_openness.json

Finished runs are kept in ``<out>.partial``, so a stopped test picks up where it was.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core_marl.openness import OpennessConfig  # noqa: E402
from experiments import picking_test, poison_test  # noqa: E402

FIXED = (0.2, 0.35, 0.5, 0.75, 0.9, 1.0)
RULES = {"paper": dict(), "fast": dict(rate=0.1), "high": dict(rate=0.1, start=0.9, high=0.95)}
FIXED_NEW = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)  # at bc_lr 4e-3, 0.05 to 0.25 copy as strongly as 0.2 to 1 at 1e-3
ARMS = [f"fixed-{w}" for w in sorted({*FIXED, *FIXED_NEW})] + list(RULES) + [f"{r}-flat" for r in RULES]
TIMED = ("fast-timed", "high-timed")
FROM_START = ("inverted", "boast")
NEEDLE = ("clean", "relapse", "inverted-late", "boast-late")
WORLDS = (*NEEDLE, "trap")


def run(world: str, seed: int, steps: int, omega: float = 0.5, learn: OpennessConfig | None = None,
        timetable: list | None = None, bc_lr: float = 1e-3) -> dict:
    if world == "trap":
        r = picking_test.run("trap", "now", seed, steps or 10_240, 9, 8, omega, learn=learn, timetable=timetable, bc_lr=bc_lr)
        curve, end = r["curve"], r["success"]
    else:
        poison, start = poison_test.CASES[world]
        r = poison_test.run(poison, start, "filter", seed, steps or 12_288, omega, learn=learn, timetable=timetable, bc_lr=bc_lr)
        curve = [c["reach"] for c in r["curve"]]
        end = curve[-1]
    return {"world": world, "seed": seed, "during": float(np.mean(curve)), "end": end, "curve": curve,
            **({"omegas": r["omegas"]} if learn else {"omega": "timed" if timetable else omega})}


def _job(job: tuple) -> list[dict]:
    """One fixed run, or a learning run and then its flat twin."""
    world, seed, arm, steps, timetable, bc_lr = job
    if timetable:
        return [{"arm": arm, **run(world, seed, steps, timetable=timetable, bc_lr=bc_lr)}]
    if arm not in RULES:
        return [{"arm": arm, **run(world, seed, steps, float(arm.split("-")[1]), bc_lr=bc_lr)}]
    learned = run(world, seed, steps, learn=OpennessConfig(**RULES[arm]), bc_lr=bc_lr)
    if bc_lr != 1e-3:  # the flat twins were only run at the old rate
        return [{"arm": arm, **learned}]
    flat = run(world, seed, steps, float(np.mean(learned["omegas"])), bc_lr=bc_lr)
    return [{"arm": arm, **learned}, {"arm": f"{arm}-flat", **flat}]


def interval(diffs: np.ndarray, draws: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval for the mean of paired differences."""
    picks = np.random.default_rng(0).integers(len(diffs), size=(draws, len(diffs)))
    return tuple(np.percentile(diffs[picks].mean(1), [2.5, 97.5]))


def timed_jobs(rows: list[dict], seeds: int, steps: int, bc_lr: float) -> list[tuple]:
    """The jobs added later; ``rows`` is the finished main test, which the timetables come from."""
    def timetable(arm: str, world: str) -> list:
        own = "trap" if world == "trap" else "clean"
        return np.mean([r["omegas"] for r in rows if (r["arm"], r["world"]) == (arm[:-6], own)], axis=(0, 2)).tolist()
    fixed = ("fixed-0.2", "fixed-0.5", "fixed-0.9" if bc_lr == 1e-3 else "fixed-0.05")
    return ([(w, s, arm, steps, timetable(arm, w), bc_lr) for s in range(seeds) for w in WORLDS for arm in TIMED]
            + [(w, s, arm, steps, None, bc_lr) for s in range(8) for w in FROM_START for arm in (*fixed, "fast", "high")])


def report(rows: list[dict]) -> None:
    worlds = [w for w in WORLDS if any(r["world"] == w for r in rows)]
    seeds = sorted({r["seed"] for r in rows})
    half = len(seeds) // 2
    for key in ("during", "end"):
        table = {(r["arm"], r["world"], r["seed"]): r[key] for r in rows}
        arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
        score = {a: np.array([[table[a, w, s] for s in seeds] for w in worlds]) for a in arms}
        # One more row: the average over all worlds, for "one setting everywhere"
        score = {a: np.vstack([x, x.mean(0)]) for a, x in score.items()}
        print(f"\nsuccess {'averaged over training' if key == 'during' else 'at the end'}, {len(seeds)} seeds\n"
              f"{'':12}" + "".join(f"{w:>15}" for w in (*worlds, "all worlds")))
        for a in arms:
            print(f"{a:12}" + "".join(f"{v:15.1%}" for v in score[a].mean(1)))
        fixed = [a for a in arms if a.startswith("fixed")]
        print("\npaired differences in points, with 95% intervals; best fixed is chosen on the first half "
              "of the seeds and compared on the second")
        for i, w in enumerate((*worlds, "all worlds")):
            best = max(fixed, key=lambda a: score[a][i, :half].mean())
            for rule in RULES:
                out = []
                for other, part in ((best, slice(half, None)), (f"{rule}-flat", slice(None))):
                    if other not in score:
                        continue
                    d = 100 * (score[rule][i, part] - score[other][i, part])
                    low, high = interval(d)
                    out.append(f"vs {other:10} {d.mean():+6.1f} ({low:+6.1f} to {high:+6.1f})")
                print(f"  {w:14} {rule:6} " + "   ".join(out))
    print("\nlearned openness: start > end of run, and the highest and lowest any agent had")
    for w in worlds:
        for rule in RULES:
            o = np.array([r["omegas"] for r in rows if (r["arm"], r["world"]) == (rule, w)])
            print(f"  {w:14} {rule:6} mean {o.mean():.2f}   {o[:, 0].mean():.2f} > {o[:, -1].mean():.2f}   "
                  f"highest {o.max():.2f}  lowest {o.min():.2f}")


def report_timed(main_rows: list[dict], rows: list[dict]) -> None:
    for key in ("during", "end"):
        table = {(r["arm"], r["world"], r["seed"]): r[key] for r in main_rows + rows}
        print(f"\n{key}: rule, its timed twin, and the paired difference in points with a 95% interval")
        for arm in TIMED:
            seeds = sorted({r["seed"] for r in rows if r["arm"] == arm})
            rule, timed = (np.array([[table[x, w, s] for s in seeds] for w in WORLDS]) for x in (arm[:-6], arm))
            for w, x, y in zip((*WORLDS, "all worlds"), np.vstack([rule, rule.mean(0)]), np.vstack([timed, timed.mean(0)])):
                low, high = interval(100 * (x - y))
                print(f"  {w:14} {arm[:-6]:6} {x.mean():5.0%} {y.mean():5.0%}  {100 * (x - y).mean():+6.1f} ({low:+6.1f} to {high:+6.1f})")
        for w in FROM_START:
            print(f"  {w} from the start: " + ", ".join(
                f"{arm} {np.mean([r[key] for r in rows if (r['world'], r['arm']) == (w, arm)]):.0%}"
                for arm in ARMS if any((r["world"], r["arm"]) == (w, arm) for r in rows)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--steps", type=int, default=0, help="training steps per agent; default 12288 (needle), 10240 (trap)")
    p.add_argument("--bc-lr", type=float, default=1e-3, help="copying rate at openness 1; now 4e-3 by default in training")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timed", type=Path, help="run the jobs added later, given the results of the main test")
    p.add_argument("--report-only", action="store_true", help="print the tables of a finished test")
    a = p.parse_args()
    if a.report_only:
        report(json.loads(a.out.read_text())["runs"])
        return
    main_rows = json.loads(a.timed.read_text())["runs"] if a.timed else []
    partial = Path(f"{a.out}.partial")
    rows = [json.loads(line) for line in partial.read_text().splitlines()] if partial.exists() else []
    done = {(r["world"], r["seed"], r["arm"]) for r in rows}
    jobs = (timed_jobs(main_rows, a.seeds, a.steps, a.bc_lr) if a.timed else
            [(w, s, arm, a.steps, None, a.bc_lr) for s in range(a.seeds) for w in WORLDS
             for arm in [f"fixed-{x}" for x in (FIXED if a.bc_lr == 1e-3 else FIXED_NEW)] + list(RULES)])
    jobs = [j for j in jobs if j[:3] not in done]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers, partial.open("a") as f:
        for new in workers.imap_unordered(_job, jobs):
            new = json.loads(json.dumps(new), parse_float=lambda x: round(float(x), 4))
            rows += new
            f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in new))
            f.flush()
    rows.sort(key=lambda r: ((*WORLDS, *FROM_START).index(r["world"]), (*ARMS, *TIMED).index(r["arm"]), r["seed"]))
    a.out.write_text('{"runs":[\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]}\n")
    partial.unlink()
    print(f"{len(jobs)} jobs in {time.time() - began:.0f}s")
    if a.timed:
        report_timed(main_rows, rows)
    else:
        report(rows)


if __name__ == "__main__":
    main()
