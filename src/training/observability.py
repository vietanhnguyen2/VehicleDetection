"""Reproducible seeding, console/file logging setup, and iteration log formatting."""

from __future__ import annotations

import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_HANDLER_MARKER = "_vd_training_handler"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_training_logging(output_dir: str | Path) -> Path:
    """Route logs to both console and `<output_dir>/logs/train_<timestamp>.log`."""
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"train_{timestamp}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root_logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_path, encoding="utf-8"),
    ):
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_MARKER, True)
        root_logger.addHandler(handler)

    return log_path


def format_iteration_log(
    global_step: int,
    losses: Mapping[str, float],
    learning_rates: Sequence[float],
    *,
    updates: int | None = None,
) -> str:
    """Format an arbitrary model's loss dictionary and learning rates for logging."""
    rates = [f"{lr:.6g}" for lr in learning_rates]
    lr_text = rates[0] if len(rates) == 1 else f"[{', '.join(rates)}]"
    scope = "batch" if updates is None else "run mean"
    progress = "" if updates is None else f" | updates_this_run={updates}"
    lr_label = "lr" if updates is None else "lr(next)"

    ordered_keys = sorted(losses.keys(), key=lambda name: (name != "total", name))
    loss_text = " | ".join(f"{name}={losses[name]:.4f}" for name in ordered_keys)
    return (
        f"Train | iter={global_step}{progress} | {lr_label}={lr_text} "
        f"| loss({scope}): {loss_text}"
    )
