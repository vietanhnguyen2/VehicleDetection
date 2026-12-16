"""Detector-agnostic iteration-based training, validation, and checkpoint orchestrator."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.config.experiment import ExperimentConfig, save_experiment_config
from src.data.contracts import move_targets_to_device
from src.data.sampler import ResumableBatchSampler
from src.detectors.base import BaseDetectorAdapter
from src.evaluation.evaluator import evaluate_detector
from src.evaluation.metrics import DetectionEvaluator
from src.training.checkpointing import load_checkpoint, save_checkpoint, save_weights
from src.training.monitor import EarlyStopping, TrainingHistory, plot_loss_history
from src.training.observability import format_iteration_log
from src.training.optimization import build_lr_scheduler, build_optimizer

logger = logging.getLogger(__name__)


class Trainer:
    """Unified iteration-based trainer compatible with any registered BaseDetectorAdapter.

    Key reliability features distilled from our reference pipelines:
      - Cycles a finite DataLoader up to an absolute `max_iterations` global step target.
      - Supports CUDA FP16 AMP + GradScaler with overflow detection (skips step,
        scheduler, and logging on overflow while consuming the batch cursor).
      - Atomic checkpointing with `validation_pending` crash recovery.
      - First-N-iteration wall-clock timing report (`training_timing.json`).
      - Resumable `ResumableBatchSampler`, `EarlyStopping`, and JSONL `TrainingHistory`.
      - Saves `resolved_config.json` and `run_summary.json` for experiment reproducibility.
    """

    def __init__(
        self,
        model: BaseDetectorAdapter,
        train_loader: DataLoader,
        config: ExperimentConfig,
        *,
        val_loader: DataLoader | None = None,
        evaluator: DetectionEvaluator | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        device: torch.device | str | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.log = log or logger
        self.device = torch.device(device if device is not None else config.resolve_device())
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.evaluator = evaluator

        if (self.val_loader is None) != (self.evaluator is None):
            raise ValueError("Supply both val_loader and evaluator, or neither")

        sampler = getattr(train_loader, "batch_sampler", None)
        self.batch_sampler = sampler if isinstance(sampler, ResumableBatchSampler) else None

        self.optimizer = (
            optimizer
            if optimizer is not None
            else build_optimizer(self.model, config.training.optimizer)
        )
        self.scheduler = (
            scheduler
            if scheduler is not None
            else build_lr_scheduler(self.optimizer, config.training)
        )
        self.amp_enabled = bool(config.training.amp_enabled and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.output_dir = Path(config.output_dir)
        self.checkpoint_dir = (
            self.output_dir / config.training.checkpoint.dir_name
            if config.training.checkpoint.enabled
            else None
        )

        self.global_step = 0
        self.best_metric: float | None = None
        self.monitor_metric = config.training.early_stopping.monitor
        self.validation_pending = False
        self.validation_history: list[dict[str, Any]] = []
        self.early_stopping = EarlyStopping(
            patience=config.training.early_stopping.patience,
            min_delta=config.training.early_stopping.min_delta,
        )
        self.history = TrainingHistory()
        self._history_prepared = False
        self.stop_reason: str | None = None
        self._train_iterator = None
        self._last_learning_rates: list[float] = []
        self._last_step_metrics: dict[str, float] = {}
        self._iteration_seconds: list[float] = []
        self._timing_devices: list[str] = []

    def _next_batch(self):
        if self._train_iterator is None:
            self._train_iterator = iter(self.train_loader)
        try:
            return next(self._train_iterator)
        except StopIteration:
            self._train_iterator = iter(self.train_loader)
            try:
                return next(self._train_iterator)
            except StopIteration:
                raise ValueError(
                    "train_loader produced no batches; it must be non-empty and re-iterable"
                ) from None

    def train_one_step(self) -> dict[str, float] | None:
        """Execute one gradient update; return detached loss dict or None on AMP overflow."""
        self.model.train()
        images, targets = self._next_batch()
        images = [img.to(self.device) for img in images]
        targets = move_targets_to_device(targets, self.device)

        self.model.set_training_progress(self.global_step, self.config.training.max_iterations)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.amp_enabled,
        ):
            step_output = self.model.compute_loss(images, targets)

        total_loss = step_output.total_loss
        if not self.amp_enabled and not bool(torch.isfinite(total_loss).item()):
            raise FloatingPointError(
                f"Non-finite loss detected at iter={self.global_step + 1}: {total_loss.item()}"
            )

        self.scaler.scale(total_loss).backward()

        grad_clip = self.config.training.optimizer.grad_clip_norm
        if grad_clip is not None and grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

        self._last_learning_rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        previous_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.batch_sampler is not None:
            self.batch_sampler.mark_batch_complete()

        if self.amp_enabled and self.scaler.get_scale() < previous_scale:
            self.log.warning(
                "AMP overflow before iter=%d: skipped update (scale=%g)",
                self.global_step + 1,
                self.scaler.get_scale(),
            )
            return None

        self._last_step_metrics = step_output.metrics
        self.global_step += 1
        if self.scheduler is not None:
            self.scheduler.step()

        values = {name: float(val.detach().item()) for name, val in step_output.losses.items()}
        values["total"] = float(total_loss.detach().item())
        return values

    def _checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "experiment_id": self.config.experiment_id,
            "run_name": self.config.run_name,
            "architecture": self.config.model.architecture,
            "variant": self.config.model.variant,
            "monitor_metric": self.monitor_metric,
        }

    def _save_resume_checkpoint(self) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        path = save_checkpoint(
            self.model,
            self.optimizer,
            self.checkpoint_dir / "last_checkpoint.pth",
            global_step=self.global_step,
            best_metric=self.best_metric,
            validation_pending=self.validation_pending,
            scheduler=self.scheduler,
            sampler=self.batch_sampler,
            loader_generator=getattr(self.train_loader, "generator", None),
            scaler=self.scaler,
            early_stopping=self.early_stopping,
            metadata=self._checkpoint_metadata(),
        )
        self.log.info(
            "Saved checkpoint | iter=%d | validation_pending=%s | %s",
            self.global_step,
            self.validation_pending,
            path,
        )
        return path

    def _report_training_timing(self) -> None:
        timing_file = self.config.training.logging.timing_file
        if timing_file is None or not self._iteration_seconds:
            return
        seconds = self._iteration_seconds
        report = {
            "experiment_id": self.config.experiment_id,
            "architecture": self.config.model.architecture,
            "variant": self.config.model.variant,
            "global_step_start": 1,
            "global_step_end": len(seconds),
            "iterations": len(seconds),
            "total_seconds": sum(seconds),
            "mean_seconds_per_iteration": sum(seconds) / len(seconds),
            "min_seconds_per_iteration": min(seconds),
            "max_seconds_per_iteration": max(seconds),
            "devices": list(self._timing_devices),
            "batch_size": (
                self.batch_sampler.batch_size
                if self.batch_sampler is not None
                else getattr(self.train_loader, "batch_size", None)
            ),
            "num_workers": getattr(self.train_loader, "num_workers", None),
            "includes_data_loading_and_startup": True,
            "excluded_work": ["validation", "checkpointing", "logging"],
        }
        out_path = self.output_dir / timing_file
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        self.log.info(
            "Timing @ iter %d | mean=%.4fs/iter | min=%.4fs | max=%.4fs | saved=%s",
            len(seconds),
            report["mean_seconds_per_iteration"],
            report["min_seconds_per_iteration"],
            report["max_seconds_per_iteration"],
            out_path,
        )

    def _validate(self) -> dict[str, Any]:
        assert self.val_loader is not None and self.evaluator is not None
        results = evaluate_detector(
            self.model,
            self.val_loader,
            self.evaluator,
            device=self.device,
            global_step=self.global_step,
            verbose=True,
            log=self.log,
        )
        (self.output_dir / "validation_metrics.json").write_text(
            json.dumps({"global_step": self.global_step, **results}, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        score = float(results.get(self.monitor_metric, -1.0))
        if (
            math.isfinite(score)
            and score >= 0.0
            and (self.best_metric is None or score > self.best_metric)
        ):
            self.best_metric = score
            if self.checkpoint_dir is not None and self.config.training.checkpoint.save_best:
                best_path = save_weights(self.model, self.checkpoint_dir / "best_weights.pth")
                self.log.info(
                    "Saved best weights | iter=%d | %s=%.4f | %s",
                    self.global_step,
                    self.monitor_metric,
                    score,
                    best_path,
                )

        self.validation_history.append({"global_step": self.global_step, "metrics": results})
        history_metrics = {
            key: (float(results[key]) if math.isfinite(float(results[key])) else None)
            for key in (
                "map",
                "map_50",
                "map_75",
                "map_small",
                "map_medium",
                "map_large",
                "mar_100",
            )
            if key in results
        }
        self.history.append("validation", self.global_step, metrics=history_metrics)
        self.early_stopping.update(score)
        if self.early_stopping.patience > 0:
            self.log.info(
                "Early stopping | iter=%d | checks_without_improvement=%d/%d",
                self.global_step,
                self.early_stopping.bad_validations,
                self.early_stopping.patience,
            )
        self.validation_pending = False
        return results

    def resume(self, checkpoint_path: str | Path) -> dict[str, Any]:
        """Restore full training state from `last_checkpoint.pth`."""
        self.early_stopping = EarlyStopping(
            patience=self.config.training.early_stopping.patience,
            min_delta=self.config.training.early_stopping.min_delta,
        )
        progress = load_checkpoint(
            self.model,
            self.optimizer,
            checkpoint_path,
            scheduler=self.scheduler,
            sampler=self.batch_sampler,
            loader_generator=getattr(self.train_loader, "generator", None),
            scaler=self.scaler,
            early_stopping=self.early_stopping,
        )
        self.global_step = progress["global_step"]
        self.best_metric = progress["best_metric"]
        if self.early_stopping.best_score is None:
            self.early_stopping.best_score = self.best_metric
        self.validation_pending = progress["validation_pending"]
        self._iteration_seconds = []
        self._timing_devices = []
        self._train_iterator = None
        self.validation_history = []
        self.history = TrainingHistory()
        self._history_prepared = False
        self.stop_reason = None
        self.log.info(
            "Resumed from %s | iter=%d | best_%s=%s | validation_pending=%s",
            checkpoint_path,
            self.global_step,
            self.monitor_metric,
            self.best_metric,
            self.validation_pending,
        )
        return progress

    def train(self, max_iterations: int | None = None) -> dict[str, float]:
        """Train up to an ABSOLUTE `max_iterations` global step target."""
        target_iters = (
            self.config.training.max_iterations if max_iterations is None else max_iterations
        )
        if (
            isinstance(target_iters, bool)
            or not isinstance(target_iters, int)
            or target_iters <= 0
            or target_iters < self.global_step
        ):
            raise ValueError("max_iterations must be a positive integer >= global_step")
        if self.validation_pending and self.val_loader is None:
            raise ValueError("Checkpoint has pending validation; supply val_loader and evaluator")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_experiment_config(self.config, self.output_dir / "resolved_config.json")

        log_cfg = self.config.training.logging
        ckpt_cfg = self.config.training.checkpoint
        val_interval = self.config.training.validation_interval
        self.log.info(
            "Training start | iter=%d/%d | device=%s | AMP=%s | optimizer=%s | scheduler=%s | lr=%s",
            self.global_step,
            target_iters,
            self.device,
            self.amp_enabled,
            type(self.optimizer).__name__,
            type(self.scheduler).__name__ if self.scheduler is not None else "none",
            [group["lr"] for group in self.optimizer.param_groups],
        )

        if not self._history_prepared:
            history_path = (
                self.output_dir / log_cfg.history_file if log_cfg.history_file is not None else None
            )
            self.history = TrainingHistory(history_path)
            self.history.prepare(self.global_step, validation_pending=self.validation_pending)
            self._history_prepared = True

        self.stop_reason = None
        if self.validation_pending:
            self._validate()
            self._save_resume_checkpoint()

        totals: dict[str, float] = {}
        updates = 0
        last_losses: dict[str, float] | None = None
        timing_limit = log_cfg.timing_iters

        while self.global_step < target_iters and not self.early_stopping.should_stop:
            measure = (
                log_cfg.timing_file is not None
                and self.global_step < timing_limit
                and len(self._iteration_seconds) == self.global_step
            )
            if measure:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                started = perf_counter()

            losses = self.train_one_step()
            if losses is None:
                continue

            if measure:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self._iteration_seconds.append(perf_counter() - started)
                dev_name = (
                    f"{self.device} ({torch.cuda.get_device_name(self.device)})"
                    if self.device.type == "cuda"
                    else self.device.type.upper()
                )
                if dev_name not in self._timing_devices:
                    self._timing_devices.append(dev_name)
                if self.global_step == timing_limit:
                    self._report_training_timing()

            updates += 1
            last_losses = losses
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value

            if log_cfg.log_interval > 0 and (
                updates == 1 or self.global_step % log_cfg.log_interval == 0
            ):
                self.log.info(
                    format_iteration_log(self.global_step, losses, self._last_learning_rates)
                )
                self.history.append(
                    "train",
                    self.global_step,
                    losses=losses,
                    metrics=self._last_step_metrics,
                    learning_rates=self._last_learning_rates,
                )

            final_step = self.global_step == target_iters
            validate_now = self.val_loader is not None and (
                final_step or (val_interval > 0 and self.global_step % val_interval == 0)
            )
            save_now = final_step or (
                ckpt_cfg.interval > 0 and self.global_step % ckpt_cfg.interval == 0
            )
            self.validation_pending = validate_now
            if save_now or validate_now:
                self._save_resume_checkpoint()
            if validate_now:
                self._validate()
                self._save_resume_checkpoint()

        if updates and last_losses is not None:
            self.history.append(
                "train",
                self.global_step,
                losses=last_losses,
                metrics=self._last_step_metrics,
                learning_rates=self._last_learning_rates,
            )

        if self.early_stopping.should_stop:
            self.stop_reason = "early_stopping"
            self.log.info(
                "Stopped early | iter=%d | bad_validations=%d/%d | best_%s=%s",
                self.global_step,
                self.early_stopping.bad_validations,
                self.early_stopping.patience,
                self.monitor_metric,
                self.best_metric,
            )
        else:
            self.stop_reason = "max_iterations"

        if self.checkpoint_dir is not None and ckpt_cfg.save_final:
            final_path = save_weights(self.model, self.checkpoint_dir / "final_weights.pth")
            self.log.info(
                "Saved final weights | iter=%d | reason=%s | %s",
                self.global_step,
                self.stop_reason,
                final_path,
            )

        summary = {key: val / updates for key, val in totals.items()} if updates else {}
        if updates and log_cfg.log_interval > 0:
            self.log.info(
                format_iteration_log(
                    self.global_step,
                    summary,
                    [float(group["lr"]) for group in self.optimizer.param_groups],
                    updates=updates,
                )
            )

        run_summary = {
            "experiment_id": self.config.experiment_id,
            "run_name": self.config.run_name,
            "architecture": self.config.model.architecture,
            "variant": self.config.model.variant,
            "global_step": self.global_step,
            "stop_reason": self.stop_reason,
            "monitor_metric": self.monitor_metric,
            "best_metric": self.best_metric,
            "mean_train_losses": summary,
            "num_validations": len(self.validation_history),
        }
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(run_summary, indent=2) + "\n",
            encoding="utf-8",
        )
        if (
            log_cfg.plot_file is not None
            and self.history.path is not None
            and any(row["event"] == "train" for row in self.history.records)
        ):
            plot_path = self.output_dir / log_cfg.plot_file
            plot_loss_history(self.history.path, output_path=plot_path)
            self.log.info("Saved training curves to %s", plot_path)
        self.log.info(
            "Training complete | iter=%d | reason=%s | output=%s",
            self.global_step,
            self.stop_reason,
            self.output_dir,
        )
        return summary
