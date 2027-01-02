"""Utilities for CoffeeShop: logger, metrics, and TensorBoard writer.

This module intentionally provides a very small surface so coffeeshop/train.py
can run in environments without optional logging libraries.
"""
from __future__ import annotations
from .metrics import Metrics  # noqa: F401
from typing import Dict, Optional


# ----------------------------------------------------------------------------
# Minimal logger
# ----------------------------------------------------------------------------
class _SimpleLogger:
    def info(self, data: Dict) -> None:
        """Prints structured dicts as `[STEP N] key=val ...`.

        If `step` is not provided, prints `-`.
        Non-step keys are printed in insertion order as `key=value`.
        """
        if not isinstance(data, dict):
            print(str(data))
            return
        step = data.get("step", "-")
        rest = " ".join(f"{k}={v}" for k, v in data.items() if k != "step")
        prefix = f"[STEP {step}]" if step is not None else "[STEP -]"
        print(f"{prefix} {rest}".strip())


def get_logger() -> _SimpleLogger:
    return _SimpleLogger()



# Keep the historical public import available.
from .tensorboard import TBWriter  # noqa: E402,F401


# ----------------------------------------------------------------------------
# Weights & Biases writer (optional dependency)
# ----------------------------------------------------------------------------
class WandbWriter:
    """Thin wrapper around wandb.

    Degrades gracefully to a no-op if wandb is not installed or not used.
    """

    def __init__(self, config: Dict, project: str, entity: Optional[str] = None, run_id: Optional[str] = None, use_wandb: bool = False) -> None:
        self._active = False
        if not use_wandb:
            return

        try:
            import wandb
            wandb.init(
                project=project,
                entity=entity,
                config=config,
                id=run_id,
                resume="allow"
            )
            self._active = True
            print(f"[WandbWriter] Logging to project: {project}")
        except ImportError:
            print("[WandbWriter] wandb not installed — skipping W&B logging.")

    def log(self, metrics: Dict[str, float], step: int) -> None:
        if self._active:
            import wandb
            wandb.log(metrics, step=step)

    def close(self) -> None:
        if self._active:
            import wandb
            wandb.finish()

