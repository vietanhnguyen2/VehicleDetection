"""Tests for optimizers, differential parameter groups, and LR schedulers."""

from __future__ import annotations

import pytest

from src.config import ModelConfig, OptimizerConfig, SchedulerConfig, TrainingConfig
from src.detectors import build_detector
from src.training import WarmupCosineLR, build_lr_scheduler, build_optimizer


def test_warmup_cosine_lr_profile() -> None:
    model = build_detector(ModelConfig(architecture="dummy", pretrained=False))
    opt = build_optimizer(model, OptimizerConfig(name="sgd", lr=0.1))
    sched = WarmupCosineLR(
        opt,
        total_iters=20,
        warmup_iters=4,
        warmup_factor=0.25,
        decay_start_iter=10,
        min_lr_ratio=0.1,
    )
    lrs = []
    for _ in range(21):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    assert lrs[0] == pytest.approx(0.025)
    assert lrs[4] == pytest.approx(0.1)
    assert lrs[10] == pytest.approx(0.1)
    assert lrs[20] == pytest.approx(0.01)


def test_build_optimizer_and_schedulers() -> None:
    model = build_detector(ModelConfig(architecture="dummy", pretrained=False))
    opt = build_optimizer(model, OptimizerConfig(name="adamw", lr=1e-3, backbone_lr=1e-4))
    assert len(opt.param_groups) == 2

    cfg_none = TrainingConfig(max_iterations=10, scheduler=SchedulerConfig(name="none"))
    assert build_lr_scheduler(opt, cfg_none) is None

    cfg_step = TrainingConfig(max_iterations=10, scheduler=SchedulerConfig(name="step", step_size=3, gamma=0.5))
    sched_step = build_lr_scheduler(opt, cfg_step)
    assert sched_step is not None

    cfg_ms = TrainingConfig(
        max_iterations=10, scheduler=SchedulerConfig(name="multistep", milestones=(3, 7), gamma=0.5)
    )
    sched_ms = build_lr_scheduler(opt, cfg_ms)
    assert sched_ms is not None
