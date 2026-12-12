"""Optimization, scheduling, checkpointing, monitoring and loop configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class OptimizerConfig:
    """Optimizer settings with optional differential backbone learning rate."""

    name: str = "sgd"  # "sgd", "adamw" or "musgd"
    lr: float = 0.005
    backbone_lr: float | None = None
    momentum: float = 0.9
    weight_decay: float = 1e-4
    grad_clip_norm: float | None = 10.0

    def __post_init__(self) -> None:
        self.name = self.name.strip().lower()
        if self.name not in {"sgd", "adamw", "musgd"}:
            raise ValueError("optimizer.name must be 'sgd', 'adamw', or 'musgd'")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("optimizer.lr must be finite and positive")
        if self.backbone_lr is not None and (not math.isfinite(self.backbone_lr) or self.backbone_lr <= 0):
            raise ValueError("optimizer.backbone_lr must be None or positive")
        if not math.isfinite(self.momentum) or not 0.0 <= self.momentum < 1.0:
            raise ValueError("optimizer.momentum must be in [0, 1)")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("optimizer.weight_decay must be finite and non-negative")
        if self.grad_clip_norm is not None and (not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm < 0):
            raise ValueError("optimizer.grad_clip_norm must be None or non-negative")


@dataclass
class SchedulerConfig:
    """Iteration-based learning rate schedule settings."""

    name: str = "warmup_cosine"  # "none", "step", "multistep", "warmup_cosine"
    warmup_iters: int = 200
    warmup_factor: float = 0.01
    decay_start_fraction: float = 0.6
    min_lr_ratio: float = 0.05
    step_size: int = 5000
    milestones: tuple[int, ...] = ()
    gamma: float = 0.1

    def __post_init__(self) -> None:
        self.name = self.name.strip().lower()
        if self.name not in {"none", "step", "multistep", "warmup_cosine"}:
            raise ValueError("scheduler.name must be 'none', 'step', 'multistep', or 'warmup_cosine'")
        if isinstance(self.warmup_iters, bool) or self.warmup_iters < 0:
            raise ValueError("scheduler.warmup_iters must be non-negative")
        if not math.isfinite(self.warmup_factor) or not 0.0 < self.warmup_factor <= 1.0:
            raise ValueError("scheduler.warmup_factor must be in (0, 1]")
        if not math.isfinite(self.decay_start_fraction) or not 0.0 <= self.decay_start_fraction <= 1.0:
            raise ValueError("scheduler.decay_start_fraction must be in [0, 1]")
        if not math.isfinite(self.min_lr_ratio) or not 0.0 < self.min_lr_ratio <= 1.0:
            raise ValueError("scheduler.min_lr_ratio must be in (0, 1]")
        if isinstance(self.step_size, bool) or self.step_size <= 0:
            raise ValueError("scheduler.step_size must be a positive integer")
        self.milestones = tuple(int(m) for m in self.milestones)
        if any(m <= 0 for m in self.milestones) or self.milestones != tuple(sorted(set(self.milestones))):
            raise ValueError("scheduler.milestones must be strictly increasing positive integers")
        if not math.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError("scheduler.gamma must be in (0, 1]")


@dataclass
class EarlyStoppingConfig:
    """Validation-check patience stopping settings."""

    patience: int = 5  # 0 disables early stopping
    min_delta: float = 0.001
    monitor: str = "map"

    def __post_init__(self) -> None:
        if isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience < 0:
            raise ValueError("early_stopping.patience must be a non-negative integer")
        if isinstance(self.min_delta, bool) or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("early_stopping.min_delta must be finite and non-negative")
        if not isinstance(self.monitor, str) or not self.monitor.strip():
            raise ValueError("early_stopping.monitor must be a non-empty metric name")


@dataclass
class CheckpointConfig:
    """Persistence cadence for resume checkpoints and plain weights."""

    enabled: bool = True
    dir_name: str = "checkpoints"
    interval: int = 1000
    save_best: bool = True
    save_final: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.interval, bool) or not isinstance(self.interval, int) or self.interval < 0:
            raise ValueError("checkpoint.interval must be a non-negative integer")
        if not isinstance(self.dir_name, str) or not self.dir_name.strip():
            raise ValueError("checkpoint.dir_name must be a non-empty string")


@dataclass
class LoggingConfig:
    """Training log, JSONL history, curves, and startup timing settings."""

    log_interval: int = 50
    history_file: str | None = "training_history.jsonl"
    plot_file: str | None = "training_curves.png"
    timing_file: str | None = "training_timing.json"
    timing_iters: int = 50

    def __post_init__(self) -> None:
        if isinstance(self.log_interval, bool) or not isinstance(self.log_interval, int) or self.log_interval < 0:
            raise ValueError("logging.log_interval must be a non-negative integer")
        if isinstance(self.timing_iters, bool) or not isinstance(self.timing_iters, int) or self.timing_iters <= 0:
            raise ValueError("logging.timing_iters must be a positive integer")


@dataclass
class TrainingConfig:
    """Iteration-based training loop configuration."""

    max_iterations: int = 10000
    amp_enabled: bool = True
    validation_interval: int = 1000
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            raise ValueError("training.max_iterations must be a positive integer")
        if (
            isinstance(self.validation_interval, bool)
            or not isinstance(self.validation_interval, int)
            or self.validation_interval < 0
        ):
            raise ValueError("training.validation_interval must be a non-negative integer")
