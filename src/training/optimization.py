"""Detector-neutral optimizer and iteration-based LR scheduler builders."""

from __future__ import annotations

import math

import torch

from src.config.training import OptimizerConfig, TrainingConfig
from src.detectors.base import BaseDetectorAdapter


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup, optional flat plateau, then cosine decay to `min_lr_ratio`."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_iters: int,
        warmup_iters: int,
        warmup_factor: float,
        decay_start_iter: int,
        min_lr_ratio: float,
        last_epoch: int = -1,
    ) -> None:
        if total_iters <= 0:
            raise ValueError("total_iters must be positive")
        if warmup_iters < 0:
            raise ValueError("warmup_iters must be non-negative")
        if not math.isfinite(warmup_factor) or not 0.0 < warmup_factor <= 1.0:
            raise ValueError("warmup_factor must be in (0, 1]")
        if not math.isfinite(min_lr_ratio) or not 0.0 < min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in (0, 1]")
        self.total_iters = int(total_iters)
        self.warmup_iters = int(warmup_iters)
        self.warmup_factor = float(warmup_factor)
        self.decay_start_iter = max(self.warmup_iters, int(decay_start_iter))
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        iteration = self.last_epoch
        if self.warmup_iters > 0 and iteration < self.warmup_iters:
            alpha = iteration / float(self.warmup_iters)
            factor = self.warmup_factor * (1.0 - alpha) + alpha
        elif iteration <= self.decay_start_iter or self.decay_start_iter >= self.total_iters:
            factor = 1.0
        else:
            progress = min(
                1.0,
                (iteration - self.decay_start_iter) / float(self.total_iters - self.decay_start_iter),
            )
            factor = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        return [base_lr * factor for base_lr in self.base_lrs]


def build_optimizer(
    model: BaseDetectorAdapter,
    optimizer_config: OptimizerConfig,
) -> torch.optim.Optimizer:
    """Build SGD or AdamW using adapter-defined parameter groups (e.g., differential backbone LR)."""
    param_groups = model.get_param_groups(optimizer_config)
    name = optimizer_config.name.lower()
    if name == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=optimizer_config.lr,
            momentum=optimizer_config.momentum,
            weight_decay=optimizer_config.weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            param_groups,
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
        )
    if name == "musgd":
        from ultralytics.optim.muon import MuSGD

        groups = []
        for group in param_groups:
            options = {key: value for key, value in group.items() if key != "params"}
            hybrid, plain = [], []
            for param in group["params"]:
                if param.requires_grad:
                    (hybrid if param.ndim in (2, 4) else plain).append(param)

            if hybrid:
                groups.append({**options, "params": hybrid, "use_muon": True})
            if plain:
                groups.append({**options, "params": plain, "use_muon": False})

        return MuSGD(
            groups,
            lr=optimizer_config.lr,
            momentum=optimizer_config.momentum,
            weight_decay=optimizer_config.weight_decay,
            nesterov=False,
            muon=0.2,
            sgd=1.0,
        )
    
    raise ValueError(f"Unsupported optimizer {optimizer_config.name!r}; use 'sgd' or 'adamw'")


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: TrainingConfig,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build an iteration-based LR scheduler, or None for a constant learning rate."""
    sched = training_config.scheduler
    name = sched.name.lower()
    if name == "none":
        return None
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched.step_size,
            gamma=sched.gamma,
        )
    if name == "multistep":
        if not sched.milestones:
            raise ValueError("scheduler.milestones must be non-empty when scheduler.name='multistep'")
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(sched.milestones),
            gamma=sched.gamma,
        )
    if name == "warmup_cosine":
        decay_start_iter = round(training_config.max_iterations * sched.decay_start_fraction)
        return WarmupCosineLR(
            optimizer,
            total_iters=training_config.max_iterations,
            warmup_iters=min(sched.warmup_iters, training_config.max_iterations),
            warmup_factor=sched.warmup_factor,
            decay_start_iter=decay_start_iter,
            min_lr_ratio=sched.min_lr_ratio,
        )
    raise ValueError(f"Unsupported scheduler {sched.name!r}")
