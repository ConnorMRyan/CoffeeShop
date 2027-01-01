import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.crafter_sharing import ACHIEVEMENTS, compare, measure

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "crafter_sharing.py"


def test_achievements_are_crafters():
    crafter = pytest.importorskip("crafter")
    assert sorted(ACHIEVEMENTS) == sorted(crafter.constants.achievements)


def test_parts_of_a_run_are_split_by_step():
    episodes = [{"step": s, "return": 1.0, "achievements": ["collect_wood"] if s > 900 else []} for s in range(10, 1001, 10)]
    got = measure(episodes, 1000)
    assert [got[k]["episodes"] for k in ("whole", "first_quarter", "last_tenth")] == [100, 25, 10]
    assert got["last_tenth"]["unlocked"]["collect_wood"] == 1 and got["first_quarter"]["score"] == 0


def test_comparison_of_clearly_different_groups():
    got = compare([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert got["difference"] == 5 and got["low"] > 0
    assert got["p"] == pytest.approx(2 / 252)


def test_scores_every_run_in_a_folder(tmp_path):
    for group in ("sharing", "own", "none"):
        for seed in range(2):
            run = tmp_path / f"crafter-{group}-{seed}"
            run.mkdir()
            rows = [{"step": s, "agent": "agent_0", "return": 1.0, "length": 9, "achievements": ["wake_up"]} for s in range(1, 101)]
            (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "scores.json"
    done = subprocess.run([sys.executable, str(SCRIPT), "score", str(tmp_path), "--steps", "100", "--out", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "sharing minus own | +0.00" in done.stdout
    assert set(json.loads(out.read_text())["runs"]) == {"sharing", "own", "none"}
