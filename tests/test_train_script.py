"""Runs scripts/train.py for real, on every world whose package is installed."""
import json
import os
import subprocess
import sys
import tomllib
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
    _train(tmp_path, 256, extra=["agent.bc_lr=0.01", "run.openness=0.5", "mediator.earned_trust=false"])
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


def test_independent_env_defaults_to_unshared_rewards_and_honors_override(tmp_path):
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from scripts.train import resolve_shared_reward

    assert resolve_shared_reward(OmegaConf.create({"name": "needle"}), SimpleNamespace(independent_episodes=True)) is False
    assert resolve_shared_reward(OmegaConf.create({"name": "overcooked"}), SimpleNamespace(independent_episodes=False)) is True
    assert resolve_shared_reward(OmegaConf.create({"name": "needle", "shared_reward": True}), SimpleNamespace(independent_episodes=True)) is True
    assert resolve_shared_reward(OmegaConf.create({"name": "overcooked", "shared_reward": False}), SimpleNamespace(independent_episodes=False)) is False

    (tmp_path / "sitecustomize.py").write_text(
        "from core_marl.mediator import CoffeeShopMediator as M\n"
        "orig = M.__init__\n"
        "def spy(self, env, config=None):\n"
        "    orig(self, env, config=config)\n"
        "    print('MEDIATOR_SHARED_REWARD', self.config.shared_reward, flush=True)\n"
        "M.__init__ = spy\n")
    for extra, expected in (
        ((), "False"),
        (("~env.shared_reward",), "False"),
        (("env.shared_reward=true",), "True"),
    ):
        printed = _train(tmp_path, 32, every=16, extra=extra, path=[tmp_path])
        seen = [line.split(" ", 1)[1] for line in printed.splitlines() if line.startswith("MEDIATOR_SHARED_REWARD ")]
        assert seen == [expected]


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


def test_training_and_resuming_with_the_gate(tmp_path):
    extra = ["mediator.skill_gate=true", "mediator.gate_first_success=false"]
    _train(tmp_path, 256, extra=extra)
    assert "Resumed at step 256" in _train(tmp_path, 400, extra=extra)


def test_training_and_resuming_with_earned_trust(tmp_path):
    _train(tmp_path, 256, extra=["mediator.earned_trust=true"])
    assert "Resumed at step 256" in _train(tmp_path, 400, extra=["mediator.earned_trust=true"])


def test_training_and_resuming_with_picking_advice(tmp_path):
    extra = ["mediator.picking_advice=true"]
    _train(tmp_path, 256, extra=extra)
    saved = torch.load(tmp_path / "checkpoints" / "default_run" / "checkpoint_256.pt", weights_only=False)
    assert saved["picker"]["deadly"]  # wrong steps end episodes in the needle maze
    assert "Resumed at step 256" in _train(tmp_path, 400, extra=extra)


def _evaluate(cwd, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "agent.hidden=32", f"hydra.run.dir={cwd}/eval", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=120)


def test_evaluate_plays_the_saved_agents(tmp_path):
    _train(tmp_path, 256)
    saved = tmp_path / "checkpoints" / "default_run" / "checkpoint_256.pt"
    # Give two agents networks that always know, or never know, the way: the scores must tell them apart
    from envs.needle.wrapper import PATH, PATH_ACTIONS, cell_obs
    ckpt = torch.load(saved, weights_only=False)
    for aid, shift in (("agent_0", 0), ("agent_1", 2)):
        model = {k: torch.zeros_like(v) for k, v in ckpt["agents"][aid]["model"].items()}
        for i, (cell, action) in enumerate(zip(PATH, PATH_ACTIONS)):  # one hidden unit per cell of the path
            model["actor.0.weight"][i] = 5 * torch.as_tensor(cell_obs(cell))
            model["actor.2.weight"][i, i] = 5
            model["actor.4.weight"][(action + shift) % 4, i] = 50
        ckpt["agents"][aid]["model"] = model
    torch.save(ckpt, saved)
    before = {p: p.read_bytes() for p in saved.parent.iterdir()}

    done = _evaluate(tmp_path, "env=needle", "eval.episodes=3")
    assert done.returncode == 0, done.stderr[-2000:]
    rows = [json.loads(line) for line in (tmp_path / "eval" / "evaluation.jsonl").read_text().splitlines()]
    assert sorted(r["agent"] for r in rows) == [f"agent_{i}" for i in range(4) for _ in range(3)]
    assert {(r["return"], r["length"]) for r in rows if r["agent"] == "agent_0"} == {(1.0, 15)}
    assert {(r["return"], r["length"]) for r in rows if r["agent"] == "agent_1"} == {(0.0, 1)}
    assert "agent_0: mean return 1.000 over 3 episodes" in done.stdout
    assert before == {p: p.read_bytes() for p in saved.parent.iterdir()}  # the run is left as it was


def test_evaluate_in_a_shared_world(tmp_path):
    pytest.importorskip("overcooked_ai_py")
    _train(tmp_path, 256, "overcooked")
    done = _evaluate(tmp_path, "env=overcooked", "eval.episodes=2")
    assert done.returncode == 0, done.stderr[-2000:]
    rows = [json.loads(line) for line in (tmp_path / "eval" / "evaluation.jsonl").read_text().splitlines()]
    assert [(r["agent"], r["length"]) for r in rows] == [("agent_0", 400), ("agent_1", 400)] * 2


def test_evaluate_says_when_there_is_nothing_to_load(tmp_path):
    done = _evaluate(tmp_path, "env=needle")
    assert done.returncode != 0 and "No checkpoint in" in done.stderr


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


@pytest.mark.parametrize("command", ["coffeeshop-train", "coffeeshop-evaluate"])
def test_installed_commands_find_their_code_and_settings(tmp_path, command):
    target = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"][command]
    module, function = target.split(":")
    done = subprocess.run([sys.executable, "-c", f"from {module} import {function}; {function}()", "--cfg", "job", "env=needle"],
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "name: needle" in done.stdout


@pytest.mark.parametrize("settings, independent, expected", [
    ({}, True, True),
    ({}, False, False),  # agents that share one reward have nobody better to copy
    ({"run": {"copy_from": "self"}}, True, False),
    ({"mediator": {"skill_gate": True}}, True, False),
    ({"mediator": {"earned_trust": False}}, True, False),
    ({"mediator": {"earned_trust": True}}, False, True),
])
def test_earned_trust_is_the_default_for_separate_episodes(settings, independent, expected):
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from scripts.train import resolve_earned_trust
    cfg = OmegaConf.merge({"run": {}, "mediator": {"earned_trust": "auto"}}, settings)
    assert resolve_earned_trust(cfg, SimpleNamespace(independent_episodes=independent)) is expected


def test_only_the_trust_arms_of_the_studies_use_earned_trust():
    from types import SimpleNamespace
    from hydra import compose, initialize_config_dir
    from experiments import crafter_sharing, isaac_sharing
    from scripts.train import resolve_earned_trust
    with initialize_config_dir(str(ROOT / "conf"), version_base=None):
        for arms, world, others in ((isaac_sharing.ARMS, "isaac_rl", ("self", "fixed", "gate", "none")),
                                    (crafter_sharing.GROUPS, "crafter", ("sharing", "own", "gate", "sure"))):
            on = {a for a, settings in arms.items()
                  if resolve_earned_trust(compose("config", [f"env={world}", *settings]), SimpleNamespace(independent_episodes=True))}
            assert "trust" in on and not on & set(others)
