"""Unit tests for the matched-seed Isaac-RL social-learning study harness."""
from __future__ import annotations

import json

import polars as pl
import pytest
import torch

from agents.ppo import PPOAgent, PPOConfig
from envs.isaac_rl import IsaacRLWrapper
from experiments import isaac_sharing as study
from tests.test_isaac_rl_adapter import _MockIsaacBackend


def test_protocol_and_train_commands_enforce_matched_budget_and_all_five_arms(tmp_path):
    out_file = tmp_path / "protocol.json"
    rc = study.main(["plan", "--seeds", "0,1,2", "--steps", "50000", "--out", str(out_file)])
    assert rc == 0
    proto = json.loads(out_file.read_text(encoding="utf-8"))
    assert list(proto["arms"].keys()) == ["none", "self", "fixed", "trust", "gate"]
    assert proto["budget"]["total_population_transitions"] == 200_000
    assert proto["evaluation"]["primary"] == "stochastic"
    assert proto["evaluation"]["secondary"] == "greedy"
    assert proto["environment"]["test_split_locked"] is True

    cmds = {arm: study.build_train_command(arm=arm, seed=2, steps_per_agent=50_000) for arm in study.ARMS}
    assert "run.openness=0" in cmds["none"]
    assert "run.copy_from=self" in cmds["self"]
    assert "run.copy_from=everyone" in cmds["fixed"]
    assert "mediator.earned_trust=true" in cmds["trust"]
    assert "mediator.skill_gate=true" in cmds["gate"]
    for cmd in cmds.values():
        assert "run.steps=50000" in cmd
        assert "run.seed=2" in cmd
        assert "env=isaac_rl" in cmd


def test_audit_training_budget_records_actual_transitions_and_imitation_updates(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    torch.save({"step": 1000, "agents": {}}, run_dir / "checkpoint_1000.pt")
    episodes = [
        {"step": 500, "agent": "agent_0", "return": 1.0, "length": 120},
        {"step": 1000, "agent": "agent_1", "return": -0.5, "length": 200},
    ]
    (run_dir / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in episodes) + "\n", encoding="utf-8")

    # Simulate metrics_rank0.parquet with 2 meetings and actual per-agent BC updates
    df = pl.DataFrame(
        {
            "gossip_factor": [1.0, None, 1.0, None],
            "agent_0_bc_loss": [0.4, 0.3, None, 0.2],
            "agent_1_bc_loss": [None, 0.5, None, None],
        }
    )
    parquet_path = run_dir / "metrics_rank0.parquet"
    df.write_parquet(parquet_path)

    audit = study.audit_training_budget(
        run_dir=run_dir,
        n_agents=2,
        metrics_parquet=parquet_path,
        expected_steps_per_agent=1000,
    )
    assert audit["actual_env_transitions"] == 2000
    assert audit["expected_env_transitions"] == 2000
    assert audit["meetings_recorded"] == 2
    assert audit["imitation_updates_by_agent"] == {"agent_0": 3, "agent_1": 1}
    assert audit["total_imitation_updates"] == 4


def test_evaluate_checkpoint_reports_stochastic_primary_and_greedy_secondary(tmp_path):
    def make_mock_env():
        return IsaacRLWrapper(n_agents=1, split="dev", allow_bombs=False, max_steps=4, backend=_MockIsaacBackend)

    probe_env = make_mock_env()
    agents_state = {}
    for aid in ("agent_0", "agent_1"):
        ag = PPOAgent(probe_env.obs_space, probe_env.act_space, PPOConfig(hidden_size=16, defer_values=True))
        agents_state[aid] = {"model": ag.model.state_dict()}
    probe_env.close()

    ckpt_path = tmp_path / "checkpoint_64.pt"
    torch.save({"step": 64, "agents": agents_state}, ckpt_path)

    res = study.evaluate_checkpoint(
        ckpt_path,
        make_mock_env,
        episodes_per_agent=4,
        hidden_size=16,
        eval_seed=0,
        split="dev",
    )
    assert res["primary_mode"] == "stochastic"
    assert res["secondary_mode"] == "greedy"
    assert res["stochastic"]["deterministic"] is False
    assert res["greedy"]["deterministic"] is True
    assert set(res["stochastic"]["per_agent"].keys()) == {"agent_0", "agent_1"}
    assert set(res["stochastic"]["milestone_rates"].keys()) == set(study.MILESTONES)


def test_aggregate_study_computes_matched_seed_comparisons():
    records = []
    for arm, base in (("none", 0.30), ("self", 0.32), ("fixed", 0.28), ("trust", 0.40), ("gate", 0.55)):
        for seed in (0, 1, 2):
            records.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "budget": {"actual_env_transitions": 400_000, "total_imitation_updates": 0 if arm == "none" else 128},
                    "evaluation": {
                        "stochastic": {"mean_clear_rate": base + 0.01 * seed},
                        "greedy": {"mean_clear_rate": base * 0.5 + 0.01 * seed},
                    },
                }
            )
    agg = study.aggregate_study(records)
    assert agg["arms"]["gate"]["primary_stochastic_mean_clear_rate"] == pytest.approx(0.56)
    comp = agg["comparisons"]["stochastic"]["gate_minus_none"]
    assert comp["matched_seeds"] == [0, 1, 2]
    assert comp["difference"] == pytest.approx(0.25)


def test_evaluate_cli_refuses_locked_test_split(tmp_path):
    with pytest.raises(SystemExit, match="locked test split"):
        study.main(
            [
                "evaluate",
                "--run-dir",
                str(tmp_path),
                "--arm",
                "none",
                "--seed",
                "0",
                "--split",
                "test",
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
