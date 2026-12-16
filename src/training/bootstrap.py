"""Assemble training dependencies (seed, loaders, detector, evaluator, trainer)."""

from __future__ import annotations

import logging

from src.config.experiment import ExperimentConfig
from src.data.registry import DataLoaderBundle, build_dataloaders
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import build_detector
from src.evaluation.metrics import DetectionEvaluator
from src.training.observability import seed_everything
from src.training.trainer import Trainer


def build_evaluator(config: ExperimentConfig) -> DetectionEvaluator:
    """Create the unified DetectionEvaluator configured by `config.evaluation`."""
    eval_cfg = config.evaluation
    return DetectionEvaluator(
        class_names=config.model.class_names,
        backend=eval_cfg.backend,
        iou_thresholds=eval_cfg.iou_thresholds,
        apply_ignore_regions=eval_cfg.apply_ignore_regions,
        ignore_overlap_thresh=eval_cfg.ignore_overlap_thresh,
        compute_subgroups=eval_cfg.compute_subgroups,
        max_detections=eval_cfg.max_detections,
        score_thresh=eval_cfg.score_thresh,
    )


def build_training(
    config: ExperimentConfig,
    *,
    model: BaseDetectorAdapter | None = None,
    loaders: DataLoaderBundle | None = None,
    evaluator: DetectionEvaluator | None = None,
    log: logging.Logger | None = None,
) -> Trainer:
    """Wire all dependencies for one experiment run without starting training."""
    seed_everything(config.seed)
    bundle = loaders if loaders is not None else build_dataloaders(config)
    detector = model if model is not None else build_detector(config.model)
    eval_obj = evaluator if evaluator is not None else (
        build_evaluator(config) if bundle.val is not None else None
    )

    if log is not None:
        profile = detector.model_info()
        log.info(
            "Experiment %s (%s) | arch=%s variant=%s | params=%.2fM (trainable=%.2fM) | dataset=%s",
            config.experiment_id,
            config.run_name,
            profile.architecture,
            profile.variant,
            profile.total_params / 1e6,
            profile.trainable_params / 1e6,
            config.data.dataset,
        )

    return Trainer(
        model=detector,
        train_loader=bundle.train,
        config=config,
        val_loader=bundle.val,
        evaluator=eval_obj,
        log=log,
    )
