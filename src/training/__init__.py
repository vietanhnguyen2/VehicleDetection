"""Unified training engine, optimization, checkpointing, monitoring and bootstrap."""

from src.training.bootstrap import build_evaluator, build_training
from src.training.checkpointing import (
    CHECKPOINT_FORMAT_VERSION,
    load_checkpoint,
    load_weights,
    save_checkpoint,
    save_weights,
)
from src.training.monitor import EarlyStopping, TrainingHistory, plot_loss_history
from src.training.observability import (
    configure_training_logging,
    format_iteration_log,
    seed_everything,
)
from src.training.optimization import WarmupCosineLR, build_lr_scheduler, build_optimizer
from src.training.trainer import Trainer

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "EarlyStopping",
    "Trainer",
    "TrainingHistory",
    "WarmupCosineLR",
    "build_evaluator",
    "build_lr_scheduler",
    "build_optimizer",
    "build_training",
    "configure_training_logging",
    "format_iteration_log",
    "load_checkpoint",
    "load_weights",
    "plot_loss_history",
    "save_checkpoint",
    "save_weights",
    "seed_everything",
]
