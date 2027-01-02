"""Print score curves and sharing signals: python curves.py runs/overcooked_2000000"""
import re
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

for d in sorted(p.parent for p in Path(sys.argv[1]).glob("*/DONE")):
    ea = EventAccumulator(str(d / "tb"), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]

    def series(prefix):
        x, y = [], []
        for t in tags:
            if t.startswith(prefix + "/"):
                x += [e.step for e in ea.Scalars(t)]
                y += [e.value for e in ea.Scalars(t)]
        return np.array(x), np.array(y)

    x, y = series("ep_return_social")
    n_env = len({re.search(r"env\d+", t)[0] for t in tags if t.startswith("ep_return_social/")})
    n_cook = sum(t.startswith("ep_return_social/") for t in tags) / n_env
    edges = np.linspace(0, x.max(), 9)
    curve = [y[(x > a) & (x <= b)].mean() * n_cook for a, b in zip(edges, edges[1:])]
    print(f"{d.name:12} envs={n_env} last={x.max()} score by eighth:", np.round(curve, 1))
    for name in ("bc_loss", "path_loss", "omega", "critic_quality", "judge_accuracy", "judge_moved"):
        sx, sy = series(name)
        if len(sy):
            half = sx > sx.max() / 2
            print(f"{'':12} {name}: first half {sy[~half].mean():.4f}, second half {sy[half].mean():.4f}")
    log = (d.parent / f"{d.name}.log").read_text(errors="replace")
    print(f"{'':12} tracebacks={log.count('Traceback')} sabbaticals={log.count('sabbatical_trigger')}")
