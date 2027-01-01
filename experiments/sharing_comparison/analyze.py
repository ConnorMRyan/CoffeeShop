"""Compare two arms: python analyze.py runs/overcooked_2000000 [fixed baseline [ep_return_env]]

Score = soup-delivery reward per episode for a kitchen (both cooks added,
averaged over the two environments), read from the TensorBoard logs.
ep_return_env instead scores everything the agents are trained on, including
partial credit for steps such as filling a pot.
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(sys.argv[1])
arm_a, arm_b = sys.argv[2:4] or ("shared", "baseline")
tag = sys.argv[4] if len(sys.argv) > 4 else "ep_return_social"
runs = {}
for done in sorted(root.glob("*/DONE")):
    ea = EventAccumulator(str(done.parent / "tb"), size_guidance={"scalars": 0})
    ea.Reload()
    tags = [t for t in ea.Tags()["scalars"] if t.startswith(tag + "/")]
    n_envs = len({re.search(r"env\d+", t)[0] for t in tags})
    total = {}
    for t in tags:
        for e in ea.Scalars(t):
            total.setdefault(e.step, []).append(e.value)
    steps = np.array(sorted(s for s, v in total.items() if len(v) == len(tags)))
    score = np.array([sum(total[s]) / n_envs for s in steps])
    arm, seed = done.parent.name.rsplit("_s", 1)
    runs.setdefault(arm, {})[int(seed)] = (steps, score)

seeds = sorted(set(runs.get(arm_a, {})) & set(runs.get(arm_b, {})))
if not seeds:
    sys.exit("No seed has finished both ways yet.")
end = max(runs[a][s][0][-1] for a in (arm_a, arm_b) for s in seeds)


def mean_between(arm, s, lo, hi):
    x, y = runs[arm][s]
    return y[(x > lo * end) & (x <= hi * end)].mean()


for label, lo, hi in [("first quarter", 0, .25), ("whole run", 0, 1), ("last 10%", .9, 1)]:
    on = np.array([mean_between(arm_a, s, lo, hi) for s in seeds])
    off = np.array([mean_between(arm_b, s, lo, hi) for s in seeds])
    print(f"\n{label}")
    print("  seeds   ", seeds)
    print(f"  {arm_a:8}", on.round(1), f"mean {on.mean():.1f}")
    print(f"  {arm_b:8}", off.round(1), f"mean {off.mean():.1f}")
    # Exact permutation test: arms are independent, seeds are not true pairs.
    pool = np.concatenate([on, off])
    n, diff = len(on), on.mean() - off.mean()
    picks = np.array(list(itertools.combinations(range(2 * n), n)))
    sums = pool[picks].sum(axis=1)
    perms = (2 * sums - pool.sum()) / n
    pval = np.mean(np.abs(perms) >= abs(diff) - 1e-9)
    boot = np.random.default_rng(0)
    d = [boot.choice(on, n).mean() - boot.choice(off, n).mean() for _ in range(10000)]
    print(f"  difference {diff:+.1f} (95% bootstrap {np.percentile(d, 2.5):+.1f} to "
          f"{np.percentile(d, 97.5):+.1f}), permutation p = {pval:.3f}")
