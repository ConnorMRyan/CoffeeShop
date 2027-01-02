"""Run the sharing comparison: same settings, several seeds each.

Arms: baseline (no sharing), shared (as in April), fixed (corrected sharing),
paths (shares the whole way to a success),
judge (paths, where each agent judges which shared steps would go well for it),
shuffled (judge with its verdicts dealt out at random),
own (the same updates as paths, but from the agent's own steps only).

    python run.py --steps 2000000 --seeds 0 1 2 3 4 --jobs 4

Finished runs are skipped, so it is safe to stop and start again. A run that
was interrupted starts over from step 0.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--env", default="overcooked")
p.add_argument("--steps", type=int, default=2_000_000)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--arms", nargs="+", default=["shared", "baseline"],
               choices=["shared", "baseline", "fixed", "paths", "own", "judge", "shuffled"])
p.add_argument("--jobs", type=int, default=2, help="runs at the same time")
p.add_argument("--device", default="cpu")
p.add_argument("--out", default="runs")
a = p.parse_args()

out = Path(a.out).resolve() / f"{a.env}_{a.steps}"
out.mkdir(parents=True, exist_ok=True)
# Alternate arms so that stopping early still leaves matched pairs.
todo = [(arm, s) for s in a.seeds for arm in a.arms]
todo = [(arm, s) for arm, s in todo if not (out / f"{arm}_s{s}" / "DONE").exists()]
print(f"{len(todo)} runs to do in {out}", flush=True)

env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
active, failed = {}, []
try:
    while todo or active:
        while todo and len(active) < a.jobs:
            arm, s = todo.pop(0)
            name = f"{arm}_s{s}"
            shutil.rmtree(out / name, ignore_errors=True)
            log = open(out / f"{name}.log", "w")
            cmd = [sys.executable, "coffeeshop/train.py", f"env={a.env}",
                   f"trainer.social_enabled={'false' if arm == 'baseline' else 'true'}",
                   f"mediator.sharing_fixes={'true' if arm not in ('baseline', 'shared') else 'false'}",
                   f"mediator.sharing_paths={'true' if arm in ('paths', 'own', 'judge', 'shuffled') else 'false'}",
                   f"mediator.sharing_own_only={'true' if arm == 'own' else 'false'}",
                   f"mediator.judge={dict(judge='learned', shuffled='shuffled').get(arm, 'none')}",
                   f"trainer.seed={s}", f"trainer.total_steps={a.steps}",
                   f"trainer.device={a.device}", f"trainer.run_name={name}",
                   f"trainer.checkpoint_dir={out}",
                   f"trainer.checkpoint_interval={max(a.steps // 4, 1)}"]
            active[name] = (subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log,
                                             stderr=subprocess.STDOUT), log, time.time())
            print(f"start {name}", flush=True)
        time.sleep(2)
        for name, (proc, log, t0) in list(active.items()):
            if proc.poll() is None:
                continue
            log.close()
            del active[name]
            if proc.returncode == 0:
                (out / name / "DONE").write_text(f"{time.time() - t0:.0f}s\n")
            else:
                failed.append(name)
            print(f"end {name} code={proc.returncode} {time.time() - t0:.0f}s", flush=True)
finally:
    for proc, _, _ in active.values():
        proc.terminate()
print("failed:", failed or "none")
sys.exit(bool(failed))
