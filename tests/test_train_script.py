"""Runs scripts/train.py for real, on every world whose package is installed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _train(cwd, steps, world="needle", every=128, extra=(), path=()):
    args = [f"env={world}", "agent.hidden=32", "mediator.critic_hidden=32", f"run.steps={steps}", f"run.horizon={every}",
            f"run.meeting_interval={every}", "run.meeting_interval_warmup=0", "run.checkpoint_interval=256", *extra]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [ROOT, *path]))}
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


@pytest.mark.parametrize("world, package", [("overcooked", "overcooked_ai_py"), ("crafter", "crafter"), ("nethack", "nle")])
def test_training_starts_with_the_committed_settings(tmp_path, world, package):
    pytest.importorskip(package)
    assert "Training complete" in _train(tmp_path, 32, world, every=16)


def test_crafter_records_finished_episodes_and_resumes(tmp_path):
    pytest.importorskip("crafter")
    extra = ["env.length=20", "env.num_agents=2"]
    _train(tmp_path, 256, "crafter", extra=extra)
    run = tmp_path / "checkpoints" / "default_run"
    rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) >= 2 * (256 // 20)
    assert all(row["length"] <= 20 and isinstance(row["achievements"], list) for row in rows)
    saved = torch.load(run / "checkpoint_256.pt", weights_only=False)
    assert saved["agents"]["agent_0"]["model"]["actor.net.0.net.1.weight"].shape[1] == 3  # it sees images
    assert "crafter_score" in _train(tmp_path, 300, "crafter", extra=extra)
    steps = [json.loads(line)["step"] for line in (run / "episodes.jsonl").read_text().splitlines()]
    assert steps == sorted(steps) and max(steps) > 256


def test_copying_rate_is_set_by_openness_times_bc_lr(tmp_path):
    _train(tmp_path, 256, extra=["agent.bc_lr=0.01", "run.openness=0.5"])
    ckpt = torch.load(tmp_path / "checkpoints" / "default_run" / "checkpoint_256.pt", weights_only=False)
    for saved in ckpt["agents"].values():
        assert saved["bc_optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.005)


def test_copying_only_from_yourself(tmp_path):
    # Record whose steps each agent copies, from inside the training process
    (tmp_path / "sitecustomize.py").write_text(
        "from core_marl.experience_buffer import SharedExperienceBuffer as B\n"
        "sample = B.sample\n"
        "def spy(self, *a, source=None, **k):\n"
        "    out = sample(self, *a, source=source, **k)\n"
        "    print('COPIED', source, sorted({x for o in out.observations for x in o}), flush=True)\n"
        "    return out\n"
        "B.sample = spy\n")
    printed = _train(tmp_path, 256, extra=["run.copy_from=self"], path=[tmp_path])
    copied = [line.split(" ", 2)[1:] for line in printed.splitlines() if line.startswith("COPIED")]
    assert {source for source, _ in copied} == {f"agent_{i}" for i in range(4)}
    assert all(owners in ("[]", f"['{source}']") for source, owners in copied)


def test_only_episodes_cut_by_a_time_limit_count_what_came_next(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(
        "from agents.ppo import RolloutBuffer as B\n"
        "store = B.store\n"
        "def spy(self, obs, act, reward, val, logp, terminal, cut_obs=None):\n"
        "    print('STORED', bool(terminal), cut_obs is not None, flush=True)\n"
        "    store(self, obs, act, reward, val, logp, terminal, cut_obs)\n"
        "B.store = spy\n")
    for extra, expected in (((), {"False False", "True False"}),  # wrong steps really end the episode
                            (("+env.on_mistake=back", "+env.max_steps=10"), {"False False", "True True"})):
        printed = _train(tmp_path, 64, every=32, extra=extra, path=[tmp_path])
        assert {line.split(" ", 1)[1] for line in printed.splitlines() if line.startswith("STORED")} == expected


def test_training_and_resuming_with_earned_trust(tmp_path):
    _train(tmp_path, 256, extra=["mediator.earned_trust=true"])
    assert "Resumed at step 256" in _train(tmp_path, 400, extra=["mediator.earned_trust=true"])


def test_training_and_resuming_with_picking_advice(tmp_path):
    extra = ["mediator.picking_advice=true"]
    _train(tmp_path, 256, extra=extra)
    saved = torch.load(tmp_path / "checkpoints" / "default_run" / "checkpoint_256.pt", weights_only=False)
    assert saved["picker"]["deadly"]  # wrong steps end episodes in the needle maze
    assert "Resumed at step 256" in _train(tmp_path, 400, extra=extra)


# Runs a script as a file would run, hiding the project if it happens to be installed (as it is in CI)
RUN_UNINSTALLED = """
import runpy, sys
from pathlib import Path
root, script, *args = sys.argv[1:]
sys.path = [p for p in sys.path if p and Path(p).resolve() != Path(root)]
sys.meta_path = [f for f in sys.meta_path if not getattr(f, "__module__", "").startswith("__editable__")]
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
"""


@pytest.mark.parametrize("script", ["train.py", "evaluate.py"])
def test_scripts_start_without_installing_the_project(tmp_path, script):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", RUN_UNINSTALLED, str(ROOT), str(ROOT / "scripts" / script), "--help"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
