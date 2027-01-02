from types import SimpleNamespace
import sys
from pathlib import Path

import pytest

from utils import TBWriter


class Fake:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.events = []
        self.flushed = self.closed = 0

    def add_scalar(self, tag, value, global_step):
        self.events.append((tag, value, global_step))

    def flush(self):
        self.flushed += 1

    def close(self):
        self.closed += 1


@pytest.fixture
def fake(monkeypatch):
    made = []

    def factory(**kwargs):
        made.append(Fake(**kwargs))
        return made[-1]

    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", SimpleNamespace(SummaryWriter=factory))
    return made


def test_rank_and_disable(tmp_path, fake):
    for kw in ({"rank": 1}, {"enabled": False}):
        with TBWriter(tmp_path / "not_created", **kw) as tb:
            assert not tb.active
            tb.add_scalar("test", 0.0, 1)
    assert not fake
    assert not (tmp_path / "not_created").exists()


def test_unique_sessions_and_finite_scalars(tmp_path, fake):
    with TBWriter(tmp_path) as tb:
        tb.add_scalars({"ppo/agent/loss": 1, "bad": float("nan"), "inf": float("inf")}, 16)
        first = tb.log_dir
    assert fake[0].events == [("ppo/agent/loss", 1.0, 16)]
    assert fake[0].flushed == fake[0].closed == 1
    with TBWriter(tmp_path) as tb:
        assert tb.log_dir != first
        assert Path(tb.log_dir).is_dir()


def test_periodic_clear_only_from_eligible_terminal_episodes(tmp_path, fake):
    with TBWriter(tmp_path) as tb:
        tb.observe(2, {"a": False}, {"a": {"opportunities": ["room_clear"], "achievements": ["room_clear"]}})
        tb.observe(3, {"a": True}, {"a": {"opportunities": ["room_clear"], "achievements": []}})
        tb.observe(1, {"a": True}, {"a": {"opportunities": ["room_clear"], "achievements": ["room_clear"]}})
        tb.observe(0, {"a": True}, {"a": {"achievements": ["room_clear"]}})
        tb.periodic(100, {"episode_return": 1.5, "episode_length": 10.0})
    vals = {(tag, step): val for tag, val, step in fake[0].events}
    assert vals["episodes/room_clear_eligible100", 100] == 2
    assert vals["episodes/room_clear_rate100", 100] == 0.5
    assert vals["episodes/episode_return", 100] == 1.5
    assert vals["rollout/reward_sum_mean100", 100] == 1.5


def test_no_clear_denominator_no_rate(tmp_path, fake):
    with TBWriter(tmp_path) as tb:
        tb.observe(0, {"a": True}, {"a": {"achievements": []}})
        tb.periodic(10, {})
    assert ("episodes/room_clear_eligible100", 0.0, 10) in fake[0].events
    assert not any(tag == "episodes/room_clear_rate100" for tag, *_ in fake[0].events)


def test_write_failure_disables_once_and_other_exceptions_close(tmp_path, fake, capsys):
    with TBWriter(tmp_path) as tb:
        def failure(*args, **kwargs):
            raise OSError("disk full")
        fake[0].add_scalar = failure
        tb.add_scalar("x", 1, 1)
        tb.add_scalar("x", 1, 2)
        assert not tb.active
    assert fake[0].closed == 1
    assert capsys.readouterr().out.count("Disabled") == 1
    with pytest.raises(RuntimeError):
        with TBWriter(tmp_path):
            raise RuntimeError("training failed")
    assert fake[1].flushed == fake[1].closed == 1


def test_missing_dependency_and_unwritable_path(tmp_path, monkeypatch, fake, capsys):
    f = tmp_path / "file"
    f.write_text("no directory")
    with TBWriter(f) as tb:
        assert not tb.active
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    with TBWriter(tmp_path / "missing") as tb:
        assert not tb.active
    assert capsys.readouterr().out.count("Disabled") == 2
    assert not fake
