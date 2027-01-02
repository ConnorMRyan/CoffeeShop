"""Unit tests for the frozen matched-seed Isaac-RL social-learning study."""
from __future__ import annotations

import json

import pytest

from experiments import isaac_sharing as study


def freeze(tmp_path, **kwargs):
    p = tmp_path / "protocol.json"
    proto = study.build_protocol(**kwargs)
    study.write_new(p, proto)
    return p, proto, study.sha256(p)


def test_protocol_and_train_commands_enforce_matched_budget_and_all_five_arms(tmp_path):
    out_file = tmp_path / "protocol.json"
    assert study.main(["plan", "--out", str(out_file)]) == 0
    proto = json.loads(out_file.read_text(encoding="utf-8"))
    assert list(proto["arms"]) == ["none", "self", "fixed", "trust", "gate"]
    assert proto["status"] == "frozen"
    assert proto["budget"]["total_population_transitions"] == 400_000
    assert proto["budget"]["total_study_transitions"] == 6_000_000
    assert proto["evaluation"]["primary"] == "stochastic"
    assert proto["evaluation"]["secondary"] == "greedy"
    digest = study.sha256(out_file)
    cmds = {arm: study.protocol_command(proto, digest, arm, 2) for arm in proto["arms"]}
    assert "run.openness=0" in cmds["none"]
    assert "run.copy_from=self" in cmds["self"]
    assert "mediator.earned_trust=true" in cmds["trust"]
    assert "mediator.skill_gate=true" in cmds["gate"]
    for cmd in cmds.values():
        assert "run.steps=100000" in cmd
        assert "run.seed=2" in cmd
        assert "++env.batched=true" in cmd
        assert "++env.shared_reward=false" in cmd
        assert "run.resume_checkpoint=null" in cmd
    with pytest.raises(FileExistsError):
        study.main(["plan", "--out", str(out_file)])
    with pytest.raises(ValueError, match="conflicts"):
        study.main(["train", "--protocol", str(out_file), "--arm", "none", "--seed", "0",
                    "--steps", "50000", "--dry-run"])
    with pytest.raises(ValueError, match="not in"):
        study.main(["train", "--protocol", str(out_file), "--arm", "none", "--seed", "4", "--dry-run"])


def test_stale_run_fails_before_subprocess(tmp_path, monkeypatch):
    p, proto, digest = freeze(tmp_path)
    run_dir = tmp_path / "checkpoints" / study.run_id_for("ranged", "none", 0)
    run_dir.mkdir(parents=True)
    (run_dir / "old.pt").write_bytes(b"do not overwrite")
    # Keep frozen config inputs unchanged, but isolate path resolution.
    monkeypatch.setattr(study, "load_protocol", lambda _: (proto, digest))
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study.subprocess, "run", lambda *a, **kw: pytest.fail("stale subprocess"))
    with pytest.raises(FileExistsError):
        study.main(["train", "--protocol", str(p), "--arm", "none", "--seed", "0"])
    assert (run_dir / "old.pt").read_bytes() == b"do not overwrite"


def fake_audit(tmp_path, proto, digest, arm="gate", seed=0):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    b = proto["budget"]
    n = proto["environment"]["n_agents"]
    steps = b["steps_per_agent"]
    ids = [f"agent_{i}" for i in range(n)]
    ckpt = run_dir / f"checkpoint_{steps}.pt"
    ckpt.write_bytes(b"mock checkpoint")
    artifact = {
        "schema": "coffeeshop-study-training-v1", "complete": True,
        "protocol_sha256": digest, "arm": arm, "seed": seed,
        "actual_batched": True, "actual_shared_reward": False,
        "config": study.expected_config(proto, digest, arm, seed),
        "runtime_fingerprint": proto["runtime_fingerprint"],
        "wrapper_budget": {
            "mode": "ranged", "split": "train", "total_env_steps": steps*n,
            "agent_env_steps": dict.fromkeys(ids, steps), "episodes_completed": dict.fromkeys(ids, 1),
        },
        "meetings": steps // b["meeting_interval"],
        "imitation_updates_by_agent": dict.fromkeys(ids, 2),
        "zero_lr_imitation_updates_by_agent": dict.fromkeys(ids, 1),
        "checkpoint": ckpt.name, "checkpoint_sha256": study.sha256(ckpt),
    }
    path = run_dir / "study_audit.json"
    study.write_new(path, artifact)
    return run_dir, path, artifact


def test_audit_requires_actual_counters_and_final_checkpoint(tmp_path):
    _, proto, digest = freeze(tmp_path, steps_per_agent=4000, n_agents=2)
    run_dir, artifact, data = fake_audit(tmp_path, proto, digest)
    audit = study.audit_for(run_dir, proto, digest, "gate", 0)
    assert audit["actual_env_transitions"] == 8000
    assert audit["agent_env_steps"] == {"agent_0": 4000, "agent_1": 4000}
    assert audit["total_imitation_updates"] == 4
    assert audit["zero_lr_imitation_updates_by_agent"] == {"agent_0": 1, "agent_1": 1}
    with pytest.raises(ValueError, match="identity"):
        study.audit_for(run_dir, proto, digest, "self", 0)
    data["config"]["agent"]["lr"] = .8
    artifact.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Resolved config mismatch"):
        study.audit_for(run_dir, proto, digest, "gate", 0)
    data["config"] = study.expected_config(proto, digest, "gate", 0)
    data["wrapper_budget"]["agent_env_steps"]["agent_0"] -= 1
    artifact.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Wrapper counters|wrapper counters"):
        study.audit_for(run_dir, proto, digest, "gate", 0)
    artifact.unlink()
    with pytest.raises(ValueError, match="audit missing"):
        study.audit_for(run_dir, proto, digest, "gate", 0)


def test_opportunity_conditional_rates_and_missing_metadata():
    _, one = study.episode_opportunity({"initial_enemies": 1,
                                       "opportunities": list(set(study.MILESTONES) - {"multi_kill"})})
    assert "multi_kill" not in one
    with pytest.raises(ValueError, match="Missing"):
        study.episode_opportunity({})
    with pytest.raises(ValueError, match="Invalid"):
        study.episode_opportunity({"initial_enemies": 1, "opportunities": study.MILESTONES})
    hits = dict.fromkeys(study.MILESTONES, 1)
    opp = dict.fromkeys(study.MILESTONES, 4)
    opp["multi_kill"] = 2
    raw, conditional = study.milestone_rates(hits, opp, 4)
    assert raw["multi_kill"] == .25
    assert conditional["multi_kill"] == .5
    hits["multi_kill"] = opp["multi_kill"] = 0
    assert study.milestone_rates(hits, opp, 4)[1]["multi_kill"] is None


def test_aggregate_study_computes_matched_seed_comparisons():
    records = []
    for arm, base in (("none", .30), ("self", .32), ("fixed", .28), ("trust", .40), ("gate", .55)):
        for seed in (0, 1, 2):
            records.append({"arm": arm, "seed": seed,
                            "budget": {"actual_env_transitions": 400_000, "total_imitation_updates": 0},
                            "evaluation": {"stochastic": {"mean_clear_rate": base + .01*seed},
                                           "greedy": {"mean_clear_rate": base*.5 + .01*seed}}})
    agg = study.aggregate_study(records)
    assert agg["arms"]["gate"]["primary_stochastic_mean_clear_rate"] == pytest.approx(.56)
    assert agg["comparisons"]["stochastic"]["gate_minus_none"]["difference"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="Duplicate"):
        study.aggregate_study([records[0], records[0]])
    with pytest.raises(ValueError, match="exactly once"):
        study.validate_records(records[:-1], study.build_protocol(), "digest")


def test_test_split_requires_unlock_and_complete_dev(tmp_path):
    with pytest.raises(SystemExit, match="locked test split"):
        study.main(["evaluate", "--protocol", str(tmp_path/"missing.json"),
                    "--run-dir", str(tmp_path), "--arm", "none", "--seed", "0",
                    "--split", "test", "--out", str(tmp_path / "out.json")])
    p, proto, digest = freeze(tmp_path)
    with pytest.raises(FileNotFoundError):
        study.main(["evaluate", "--protocol", str(p), "--run-dir", str(tmp_path / "run"),
                    "--arm", "none", "--seed", "0", "--split", "test", "--unlock-test",
                    "--out", str(tmp_path / "out.json")])


def test_predeclared_gate_vs_sure_protocol_and_teacher_skill_telemetry(tmp_path):
    out_file = tmp_path / "gate_vs_sure_protocol.json"
    assert study.main(["plan", "--arms", "gate,sure", "--out", str(out_file)]) == 0
    proto, digest = study.load_protocol(out_file)
    assert list(proto["arms"]) == ["gate", "sure"]
    assert proto["study_design"] == "full"
    assert proto["budget"]["total_study_transitions"] == 2_400_000

    cfg_gate = study.expected_config(proto, digest, "gate", 0)
    cfg_sure = study.expected_config(proto, digest, "sure", 0)
    assert cfg_gate["mediator"]["skill_gate"] is True
    assert cfg_gate["mediator"]["gate_first_success"] is True
    assert cfg_sure["mediator"]["skill_gate"] is True
    assert cfg_sure["mediator"]["gate_first_success"] is False

    run_dir, artifact_path, data = fake_audit(tmp_path, proto, digest, arm="sure", seed=0)
    data["imitation_updates_by_skill"] = {"room_clear": 8}
    data["teacher_updates_by_pair"] = {"agent_1<-agent_0": 8}
    data["gate_lessons_by_skill"] = {"room_clear": 2}
    data["training_skill_eligibility"] = {
        "episodes_observed": 20,
        "eligible_episodes": {"multi_kill": 10, "room_clear": 20},
        "unlocked_episodes": {"multi_kill": 4, "room_clear": 9},
        "conditional_rates": {"multi_kill": 0.4, "room_clear": 0.45},
    }
    artifact_path.write_text(json.dumps(data))
    audited = study.audit_for(run_dir, proto, digest, "sure", 0)
    assert audited["imitation_updates_by_skill"] == {"room_clear": 8}
    assert audited["teacher_updates_by_pair"] == {"agent_1<-agent_0": 8}

    records = []
    for arm, base in (("gate", 0.45), ("sure", 0.51)):
        for s in (0, 1, 2):
            records.append({
                "arm": arm,
                "seed": s,
                "budget": {
                    "actual_env_transitions": 400_000,
                    "total_imitation_updates": 240 if arm == "gate" else 120,
                    "imitation_updates_by_skill": {"room_clear": 120},
                },
                "evaluation": {
                    "stochastic": {"mean_clear_rate": base + 0.01 * s},
                    "greedy": {"mean_clear_rate": 0.22 + 0.01 * s},
                },
            })
    agg = study.aggregate_study(records)
    assert agg["comparisons"]["stochastic"]["sure_minus_gate"]["difference"] == pytest.approx(0.06)
