"""Detector-neutral adapter contract shared by all object detection families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from src.config.model import ModelConfig
from src.config.training import OptimizerConfig
from src.data.contracts import (
    DetectionPrediction,
    ModelProfile,
    TargetDict,
    TrainStepOutput,
)


class BaseDetectorAdapter(nn.Module, ABC):
    """Abstract seam hiding detector-specific preprocessing, heads, losses, and decoding.

    Every registered model family (Faster R-CNN, FCOS, DETR, YOLO, or custom
    small/occluded-vehicle variants) implements this interface so Trainer,
    DetectionEvaluator, benchmarker, and Predictor remain 100% model-agnostic.
    """

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.model_config = model_config
        self.num_classes = model_config.num_classes
        self.class_names = model_config.class_names

    @property
    def device(self) -> torch.device:
        ref = next(self.parameters(), None)
        if ref is None:
            ref = next(self.buffers(), None)
        return ref.device if ref is not None else torch.device("cpu")

    def set_training_progress(self, completed_steps: int, max_iterations: int) -> None:
        """Update optional loss schedules before a step, using completed optimizer updates."""

    @abstractmethod
    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Compute differentiable training losses for canonical images and targets."""

    @abstractmethod
    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        """Run inference and return detections in original image xyxy coordinates."""

    def forward(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict] | None = None,
    ) -> TrainStepOutput | list[DetectionPrediction]:
        if self.training:
            if targets is None:
                raise ValueError("targets are required when calling detector adapter in training mode")
            return self.compute_loss(images, targets)
        return self.predict(images)

    def _backbone_param_keywords(self) -> tuple[str, ...]:
        keywords = self.model_config.extra.get("backbone_param_keywords", ("backbone",))
        return tuple(str(k) for k in keywords)

    def get_param_groups(self, optimizer_config: OptimizerConfig) -> list[dict[str, Any]]:
        """Build optimizer parameter groups, supporting optional differential backbone_lr."""
        trainable = [(name, p) for name, p in self.named_parameters() if p.requires_grad]
        if not trainable:
            raise ValueError(f"{type(self).__name__} has no trainable parameters")

        if optimizer_config.backbone_lr is None:
            return [{"params": [p for _, p in trainable], "lr": optimizer_config.lr}]

        keywords = self._backbone_param_keywords()
        backbone_params: list[nn.Parameter] = []
        head_params: list[nn.Parameter] = []
        for name, param in trainable:
            if any(kw in name for kw in keywords):
                backbone_params.append(param)
            else:
                head_params.append(param)

        groups: list[dict[str, Any]] = []
        if head_params:
            groups.append({"params": head_params, "lr": optimizer_config.lr, "group_name": "head"})
        if backbone_params:
            groups.append(
                {
                    "params": backbone_params,
                    "lr": optimizer_config.backbone_lr,
                    "group_name": "backbone",
                }
            )
        return groups

    def model_info(self) -> ModelProfile:
        """Return static parameter counts and memory footprint for benchmark tables."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        param_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in self.buffers())
        return ModelProfile(
            architecture=self.model_config.architecture,
            variant=self.model_config.variant,
            num_classes=self.num_classes,
            class_names=self.class_names,
            total_params=total_params,
            trainable_params=trainable_params,
            param_memory_mb=round((param_bytes + buffer_bytes) / (1024 * 1024), 4),
            input_size=self.model_config.input_size,
        )
