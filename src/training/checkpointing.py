"""Atomic model weight and full resume-checkpoint persistence.

Combines Windows/Linux-safe atomic saves (write beside target -> fsync ->
os.replace) with strict versioned validation of optimizer, scheduler, sampler,
AMP GradScaler, early stopping, and pending-validation progress.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

CHECKPOINT_FORMAT_VERSION = 1


def _capture_rng_state() -> dict[str, Any]:
    """Save random streams using types supported by weights_only loading."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch, and available CUDA random streams."""
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        for device, rng_state in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(rng_state, device)


def _atomic_save(payload: Any, path: str | Path) -> Path:
    """Write beside destination and atomically replace only after a complete flush."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, dest)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return dest


def save_weights(model: nn.Module, path: str | Path) -> Path:
    """Save plain model parameters & persistent buffers (`best_weights.pth` / `final_weights.pth`)."""
    return _atomic_save(model.state_dict(), path)


def load_weights(model: nn.Module, path: str | Path, *, strict: bool = True) -> nn.Module:
    """Load either a plain weights file or the `model_state_dict` inside a resume checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    else:
        state_dict = payload
    model.load_state_dict(state_dict, strict=strict)
    return model


def _validate_progress(
    global_step: int,
    best_metric: float | None,
    validation_pending: bool = False,
) -> dict[str, Any]:
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    if not isinstance(validation_pending, bool):
        raise ValueError("validation_pending must be a boolean")
    if best_metric is not None:
        if (
            isinstance(best_metric, bool)
            or not isinstance(best_metric, Real)
            or not math.isfinite(best_metric)
        ):
            raise ValueError("best_metric must be None or a finite real number")
        best_metric = float(best_metric)
    return {
        "global_step": global_step,
        "best_metric": best_metric,
        "validation_pending": validation_pending,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str | Path,
    *,
    global_step: int,
    best_metric: float | None = None,
    validation_pending: bool = False,
    scheduler: Any = None,
    sampler: Any = None,
    loader_generator: torch.Generator | None = None,
    scaler: Any = None,
    early_stopping: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a complete resumable checkpoint after a completed training/validation boundary."""
    progress = _validate_progress(global_step, best_metric, validation_pending)
    if scheduler is not None and getattr(scheduler, "optimizer", optimizer) is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "metadata": dict(metadata or {}),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_type": type(optimizer).__name__,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scheduler_type": type(scheduler).__name__ if scheduler is not None else None,
        "progress": progress,
        "data_state": sampler.state_dict() if sampler is not None else None,
        "rng_state": _capture_rng_state(),
        "loader_rng_state": loader_generator.get_state() if loader_generator is not None else None,
        "scaler_state_dict": (
            scaler.state_dict() if scaler is not None and scaler.is_enabled() else None
        ),
        "early_stopping_state_dict": (
            early_stopping.state_dict() if early_stopping is not None else None
        ),
    }
    return _atomic_save(payload, path)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str | Path,
    *,
    scheduler: Any = None,
    sampler: Any = None,
    loader_generator: torch.Generator | None = None,
    scaler: Any = None,
    early_stopping: Any = None,
) -> dict[str, Any]:
    """Validate and restore a full training checkpoint, returning its progress dictionary."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format_version",
        "model_state_dict",
        "optimizer_state_dict",
        "optimizer_type",
        "scheduler_state_dict",
        "scheduler_type",
        "progress",
        "data_state",
        "scaler_state_dict",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(
            "File is not a complete resume checkpoint; use load_weights() for plain weight files"
        )
    if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format_version: {checkpoint['format_version']}")
    if checkpoint["optimizer_type"] != type(optimizer).__name__:
        raise ValueError(
            f"Optimizer mismatch: saved {checkpoint['optimizer_type']!r}, got {type(optimizer).__name__!r}"
        )
    scheduler_type = type(scheduler).__name__ if scheduler is not None else None
    if checkpoint["scheduler_type"] != scheduler_type:
        raise ValueError(
            f"Scheduler mismatch: saved {checkpoint['scheduler_type']!r}, got {scheduler_type!r}"
        )
    if scheduler is not None and getattr(scheduler, "optimizer", optimizer) is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")

    saved_progress = checkpoint["progress"]
    progress = _validate_progress(
        saved_progress["global_step"],
        saved_progress["best_metric"],
        saved_progress.get("validation_pending", False),
    )

    data_state = checkpoint.get("data_state")
    if data_state is not None and sampler is None:
        raise ValueError("Checkpoint contains sampler state; supply a ResumableBatchSampler")
    if sampler is not None:
        if data_state is None:
            raise ValueError("Checkpoint has no sampler state; cannot restore previous data order")
        # Validate sampler state before mutating model/optimizer weights.
        sampler.load_state_dict(data_state)

    stopping_state = checkpoint.get("early_stopping_state_dict")
    if early_stopping is not None and stopping_state is not None:
        early_stopping.load_state_dict(stopping_state)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler_state and scaler is not None and scaler.is_enabled():
        scaler.load_state_dict(scaler_state)

    # Older version-1 checkpoints did not store random streams.
    if checkpoint.get("rng_state") is not None:
        _restore_rng_state(checkpoint["rng_state"])
    if checkpoint.get("loader_rng_state") is not None and loader_generator is not None:
        loader_generator.set_state(checkpoint["loader_rng_state"])

    return {
        **progress,
        "metadata": dict(checkpoint.get("metadata") or {}),
    }
