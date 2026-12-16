"""Detector-agnostic evaluation loop preserving model training states and RNG."""

from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.detectors.base import BaseDetectorAdapter
from src.evaluation.metrics import DetectionEvaluator, format_evaluation_report

logger = logging.getLogger(__name__)


@contextmanager
def preserve_evaluation_state(model: torch.nn.Module, generator: torch.Generator | None = None):
    """Preserve every submodule's training flag and Python/NumPy/Torch RNG states."""
    modes = [(module, module.training) for module in model.modules()]
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    loader_rng = generator.get_state() if generator is not None else None
    try:
        model.eval()
        yield
    finally:
        for module, was_training in modes:
            module.training = was_training
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if loader_rng is not None and generator is not None:
            generator.set_state(loader_rng)


def evaluate_detector(
    model: BaseDetectorAdapter,
    val_loader: DataLoader,
    evaluator: DetectionEvaluator,
    *,
    device: torch.device | str | None = None,
    global_step: int | None = None,
    score_thresh: float | None = None,
    verbose: bool = True,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Evaluate any BaseDetectorAdapter across a full DataLoader without mutating state."""
    if getattr(val_loader, "drop_last", False):
        raise ValueError("Evaluation DataLoader must use drop_last=False")

    target_device = torch.device(device) if device is not None else model.device
    if score_thresh is None:
        score_thresh = evaluator.score_thresh
    evaluator.reset()
    started = time.perf_counter()
    active_log = log if log is not None else logger
    try:
        total_batches: int | None = len(val_loader)
    except TypeError:
        total_batches = None
    progress_interval = max(1, total_batches // 4) if total_batches and total_batches >= 8 else 0

    if verbose and progress_interval > 0:
        active_log.info(
            "Eval start | batches=%d | device=%s",
            total_batches,
            target_device,
        )

    with preserve_evaluation_state(model, getattr(val_loader, "generator", None)), torch.inference_mode():
        num_images = 0
        for batch_idx, (images, targets) in enumerate(val_loader, start=1):
            if len(images) != len(targets):
                raise ValueError("images and targets must contain the same number of samples")
            images_on_device = [img.to(target_device) for img in images]
            predictions = model.predict(images_on_device, score_thresh=score_thresh)
            evaluator.update(predictions, targets)
            num_images += len(targets)
            if (
                verbose
                and progress_interval > 0
                and (batch_idx % progress_interval == 0 or batch_idx == total_batches)
            ):
                elapsed = max(time.perf_counter() - started, 1e-6)
                active_log.info(
                    "Eval progress | batch=%d/%d | images=%d | %.1f img/s",
                    batch_idx,
                    total_batches,
                    num_images,
                    num_images / elapsed,
                )

    if num_images == 0:
        raise ValueError("Evaluation DataLoader yielded zero images")

    if verbose and progress_interval > 0:
        active_log.info(
            "Eval inference done | images=%d | %.1fs | computing metrics...",
            num_images,
            time.perf_counter() - started,
        )

    results = evaluator.compute()
    results["score_thresh"] = model.model_config.score_thresh if score_thresh is None else score_thresh
    results["eval_seconds"] = round(time.perf_counter() - started, 4)
    if verbose:
        report = format_evaluation_report(results, global_step=global_step)
        active_log.info("\n%s", report)
    return results
