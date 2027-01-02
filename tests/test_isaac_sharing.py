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
    cmds = {arm: study.protocol_command(proto, digest, arm, 2) for arm in study.ARMS}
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


def test_matched_gate_sure_protocol_isolated_and_dev_only(tmp_path, monkeypatch):
    p = tmp_path / "followup.json"
    assert study.main(["plan", "--arms", "gate,sure", "--out", str(p)]) == 0
    proto, digest = study.load_protocol(p)
    assert proto["study_design"] == "gate_sure_dev"
    assert proto["budget"]["total_population_transitions"] == 400_000
    assert proto["budget"]["total_study_transitions"] == 2_400_000
    assert proto["budget"]["max_possible_imitation_updates_per_agent"] == 400
    assert proto["seeds"] == [0, 1, 2]
    assert proto["environment"]["test_split_locked"]
    assert list(proto["arms"]) == ["gate", "sure"]

    gate, sure = [study.expected_config(proto, digest, arm, 0) for arm in ("gate", "sure")]
    assert gate["mediator"]["gate_first_success"] is True
    assert sure["mediator"]["gate_first_success"] is False
    for cfg in (gate, sure):
        assert cfg["mediator"]["skill_gate"] is True
        assert cfg["mediator"]["earned_trust"] is False
        assert cfg["env"]["batched"] is True and cfg["env"]["shared_reward"] is False
        assert cfg["run"]["tensorboard"] is True
        del cfg["mediator"]["gate_first_success"]
        del cfg["run"]["study_arm"]
        del cfg["run_id"]
    assert gate == sure  # all actual treatment settings except first-success match

    old = study.build_protocol()
    assert old["study_design"] == "full" and list(old["arms"]) == list(study.ARMS)
    assert study.protocol_run_id(proto, "gate", 0) == "isaac-gate-sure-ranged-gate-s0"
    assert study.protocol_run_id(old, "gate", 0) == "isaac-ranged-gate-s0"
    monkeypatch.setattr(study, "load_protocol", lambda _: (proto, digest))
    monkeypatch.setattr(study, "ROOT", tmp_path)
    original_dir = tmp_path / "checkpoints" / "isaac-ranged-gate-s0"
    original_dir.mkdir(parents=True)
    (original_dir / "original.pt").write_bytes(b"untouched")
    assert study.main(["train", "--protocol", str(p), "--arm", "gate", "--seed", "0", "--dry-run"]) == 0
    assert (original_dir / "original.pt").read_bytes() == b"untouched"
    new_dir = tmp_path / "checkpoints" / study.protocol_run_id(proto, "gate", 0)
    new_dir.mkdir()
    with pytest.raises(FileExistsError, match="refusing"):
        study.main(["train", "--protocol", str(p), "--arm", "gate", "--seed", "0", "--dry-run"])
    with pytest.raises(ValueError, match="cannot unlock test"):
        study.main(["evaluate", "--protocol", str(p), "--arm", "sure", "--seed", "0",
                    "--run-dir", str(new_dir), "--split", "test", "--unlock-test",
                    "--out", str(tmp_path / "forbidden.json")])
    assert not (tmp_path / "forbidden.json").exists()


def test_sure_requires_separate_pair_and_frozen_flag(tmp_path):
    for arms in (["sure"], ["none", "sure"], ["none", "gate", "sure"]):
        with pytest.raises(ValueError, match="separate matched"):
            study.build_protocol(arms=arms)
    p, proto, digest = freeze(tmp_path, arms=["gate", "sure"])
    assert study.load_protocol(p)[1] == digest
    proto["arms"]["sure"] = proto["arms"]["gate"]
    p.write_text(json.dumps(proto))
    with pytest.raises(ValueError, match="does not match frozen"):
        study.load_protocol(p)


def test_followup_report_paired_seed_diagnostics():
    records = []
    for arm, counts in (("gate", (1, 2, 1)), ("sure", (2, 3, 2))):
        for seed, clears in enumerate(counts):
            mode = {"mean_clear_rate": clears / 4, "mean_damage_taken": 0.5,
                    "milestone_hits": {"clean_clear": 1},
                    "per_agent": {"agent_0": {"clears": clears, "mean_damage_taken": 0.5}}}
            records.append({"arm": arm, "seed": seed, "budget": {"actual_env_transitions": 400_000,
                            "total_imitation_updates": 2, "imitation_updates_by_agent": {"agent_0": 2},
                            "zero_lr_imitation_updates_by_agent": {"agent_0": 0}},
                            "evaluation": {"stochastic": mode, "greedy": mode}})
    summary = study.aggregate_study(records)
    assert summary["comparisons"]["stochastic"]["sure_minus_gate"]["difference"] == pytest.approx(.25)
    assert summary["comparisons"]["stochastic"]["sure_minus_gate"]["p"] == .25
    row = summary["arms"]["sure"]["diagnostics_by_seed"][1]
    assert row["stochastic"]["per_agent_clears"] == {"agent_0": 3}
    assert row["stochastic"]["clean_clears"] == 1
    assert row["imitation_updates_by_agent"] == {"agent_0": 2}


def test_followup_audit_requires_reconciled_telemetry(tmp_path):
    _, proto, digest = freeze(tmp_path, arms=["gate", "sure"])
    run_dir, artifact_path, data = fake_audit(tmp_path, proto, digest, arm="sure")
    with pytest.raises(ValueError, match="Incomplete training telemetry"):
        study.audit_for(run_dir, proto, digest, "sure", 0)

    ids = list(data["imitation_updates_by_agent"])
    telemetry = study.StudyTelemetry(ids)
    infos = {aid: {"initial_enemies": 2 if i % 2 else 1,
                   "opportunities": list(study.MILESTONES if i % 2 else set(study.MILESTONES) - {"multi_kill"}),
                   "unlocked": ["room_clear"] if i % 2 else [], "achievements": ["room_clear"] if i % 2 else []}
             for i, aid in enumerate(ids)}
    telemetry.observe(dict.fromkeys(ids, False), infos)
    telemetry.observe(dict.fromkeys(ids, True), infos)
    for i, aid in enumerate(ids):
        teacher = ids[(i + 1) % len(ids)]
        telemetry.observe_plan([(teacher, "room_clear", 1.0)])
        for _ in range(2):
            telemetry.observe_imitation(aid, teacher, "room_clear", gated=True)
    data.update(telemetry.summary())
    artifact_path.write_text(json.dumps(data))
    audit = study.audit_for(run_dir, proto, digest, "sure", 0)
    assert audit["imitation_updates_by_skill"] == {"room_clear": 8}
    assert sum(audit["gate_teacher_skill_updates"].values()) == 8
    assert audit["training_skill_eligibility"]["eligible_episodes"]["multi_kill"] == 2
    assert audit["training_skill_eligibility"]["conditional_rates"]["room_clear"] == .5
    data["teacher_updates_by_pair"]["agent_0<-agent_1"] += 1
    artifact_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="imitation totals mismatch"):
        study.audit_for(run_dir, proto, digest, "sure", 0)


def test_training_telemetry_does_not_infer_opportunity_from_unlock():
    t = study.StudyTelemetry(["a"])
    info = {"initial_enemies": 1, "opportunities": list(set(study.MILESTONES) - {"multi_kill"}),
            "unlocked": ["multi_kill"], "achievements": ["multi_kill"]}
    with pytest.raises(ValueError, match="without opportunity"):
        t.observe({"a": True}, {"a": info})
    t = study.StudyTelemetry(["a"])
    info["unlocked"], info["achievements"] = [], []
    t.observe({"a": False}, {"a": info})
    info["initial_enemies"] = 2
    info["opportunities"] = list(study.MILESTONES)
    with pytest.raises(ValueError, match="changed within episode"):
        t.observe({"a": True}, {"a": info})
