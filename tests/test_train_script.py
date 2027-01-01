"""Runs scripts/train.py for real on the needle world."""
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _train(cwd, steps):
    args = ["env=needle", "agent.hidden=32", "mediator.critic_hidden=32", f"run.steps={steps}", "run.horizon=128",
            "run.meeting_interval=128", "run.meeting_interval_warmup=0", "run.checkpoint_interval=256"]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return done.stdout + done.stderr


def test_each_agent_trains_its_own_network_and_resumes(tmp_path):
    _train(tmp_path, 256)
    saved = tmp_path / "checkpoints" / "default_run" / "checkpoint_256.pt"
    ckpt = torch.load(saved, weights_only=False)
    weights = [a["model"]["actor.0.weight"] for a in ckpt["agents"].values()]
    assert len(weights) == 4
    assert not any(torch.equal(weights[0], w) for w in weights[1:])
    assert "Resumed at step 256" in _train(tmp_path, 300)

    # A checkpoint from before agents had their own networks still loads
    old = {**ckpt, **{k: ckpt["agents"]["agent_0"][k] for k in ("model", "optimizer")}}
    del old["agents"]
    torch.save(old, saved)
    assert "Resumed at step 256" in _train(tmp_path, 300)
