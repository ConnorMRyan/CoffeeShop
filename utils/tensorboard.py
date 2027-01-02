"""Local rank-zero scalar telemetry. Logging never controls the learner."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import tempfile


class TBWriter:
    """Best-effort SummaryWriter with bounded queue, unique session and no server."""

    def __init__(self, log_dir: str | Path, *, enabled: bool = True, rank: int = 0):
        self._writer = None
        self._warned = False
        self.log_dir = None
        self._clears = deque(maxlen=100)
        self._rewards = deque(maxlen=100)
        if not enabled or rank != 0:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
            base = Path(log_dir)
            base.mkdir(parents=True, exist_ok=True)
            self.log_dir = Path(tempfile.mkdtemp(prefix="session-", dir=base))
            self._writer = SummaryWriter(log_dir=str(self.log_dir), max_queue=100, flush_secs=30)
            print(f"[TensorBoard] Local events: {self.log_dir}")
        except Exception as exc:
            self._disable(exc)

    @property
    def active(self) -> bool:
        return self._writer is not None

    def _disable(self, exc: Exception) -> None:
        writer, self._writer = self._writer, None
        if not self._warned:
            print(f"[TensorBoard] Disabled; training continues: {exc}")
            self._warned = True
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if not self.active:
            return
        try:
            value = float(value)
            if math.isfinite(value):
                self._writer.add_scalar(tag, value, global_step=step)
        except Exception as exc:
            self._disable(exc)

    def add_scalars(self, metrics, step: int) -> None:
        for tag, value in metrics.items():
            self.add_scalar(tag, value, step)

    def observe(self, reward, done, infos) -> None:
        """Only terminal episodes with explicit opportunity metadata count for clear."""
        if not self.active:
            return
        self._rewards.append(float(reward))
        for aid, finished in done.items():
            if finished:
                info = infos.get(aid, {})
                opportunities = info.get("opportunities")
                achievements = info.get("achievements")
                eligible = isinstance(opportunities, (list, tuple)) and "room_clear" in opportunities
                known = isinstance(achievements, (list, tuple, set))
                # Keep a window of all recent finished episodes, even ineligible ones.
                self._clears.append(int("room_clear" in achievements) if eligible and known else None)

    def periodic(self, step: int, summary: dict) -> None:
        if not self.active:
            return
        if self._rewards:
            self.add_scalar("rollout/reward_sum_mean100", sum(self._rewards) / len(self._rewards), step)
        for tag, value in summary.items():
            self.add_scalar(f"episodes/{tag}", value, step)
        if self._clears:
            eligible = [v for v in self._clears if v is not None]
            self.add_scalar("episodes/room_clear_eligible100", len(eligible), step)
            if eligible:
                self.add_scalar("episodes/room_clear_rate100", sum(eligible) / len(eligible), step)

    def flush(self) -> None:
        if self.active:
            try:
                self._writer.flush()
            except Exception as exc:
                self._disable(exc)

    def close(self) -> None:
        self.flush()
        writer, self._writer = self._writer, None
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                self._disable(exc)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
