"""Shared Torchvision detection adapter handling 0-based <-> 1-based label mapping.

Torchvision detectors (Faster R-CNN, FCOS, RetinaNet) reserve label 0 for
background and expect foreground targets in `1..C`. This base class translates
between the framework's canonical 0-based `0..C-1` space and Torchvision's
1-based space so every downstream component sees identical contracts.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor, nn

from src.config.model import ModelConfig
from src.data.contracts import (
    DetectionPrediction,
    TargetDict,
    TrainStepOutput,
    validate_images,
    validate_targets,
)
from src.data.transform import Normalize
from src.detectors.base import BaseDetectorAdapter


class TorchvisionDetectionAdapter(BaseDetectorAdapter):
    """Wrap any torchvision.models.detection model behind BaseDetectorAdapter."""

    def __init__(self, model_config: ModelConfig, detector: nn.Module) -> None:
        super().__init__(model_config)
        self.detector = detector
        # Keep resize/padding, but use the shared normalization implementation.
        if hasattr(detector, "transform"):
            detector.transform.normalize = Normalize(
                mean=detector.transform.image_mean,
                std=detector.transform.image_std,
            )

    def _backbone_param_keywords(self) -> tuple[str, ...]:
        default = ("detector.backbone", "backbone")
        configured = self.model_config.extra.get("backbone_param_keywords")
        return tuple(str(k) for k in configured) if configured else default

    def _to_torchvision_targets(
        self,
        targets: Sequence[TargetDict],
        device: torch.device,
    ) -> list[dict[str, Tensor]]:
        tv_targets: list[dict[str, Tensor]] = []
        for target in targets:
            boxes = target["boxes"].to(device=device, dtype=torch.float32)
            # Shift canonical 0..C-1 foreground classes to Torchvision 1..C
            labels = target["labels"].to(device=device, dtype=torch.int64) + 1
            tv_targets.append({"boxes": boxes, "labels": labels})
        return tv_targets

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        image_list = [img.to(self.device) for img in validate_images(images)]
        target_list = validate_targets(targets, num_classes=self.num_classes)
        if len(image_list) != len(target_list):
            raise ValueError("images and targets must have the same batch size")

        tv_targets = self._to_torchvision_targets(target_list, self.device)
        was_training = self.detector.training
        self.detector.train()
        try:
            loss_dict: dict[str, Tensor] = self.detector(image_list, tv_targets)
        finally:
            self.detector.train(was_training)

        if not isinstance(loss_dict, dict) or not loss_dict:
            raise RuntimeError(
                f"{type(self.detector).__name__} returned unexpected training output: {type(loss_dict).__name__}"
            )
        losses = {str(k): v.reshape(()) for k, v in loss_dict.items()}
        total_loss = sum(losses.values())
        return TrainStepOutput(total_loss=total_loss, losses=losses)

    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        image_list = [img.to(self.device) for img in validate_images(images)]
        thresh = self.model_config.score_thresh if score_thresh is None else float(score_thresh)

        was_training = self.detector.training
        self.detector.eval()
        try:
            raw_outputs: list[dict[str, Any]] = self.detector(image_list)
        finally:
            self.detector.train(was_training)

        predictions: list[DetectionPrediction] = []
        for img, output in zip(image_list, raw_outputs):
            h, w = int(img.shape[-2]), int(img.shape[-1])
            boxes = output["boxes"].to(torch.float32)
            scores = output["scores"].to(torch.float32)
            # Shift Torchvision 1..C labels back to canonical 0..C-1
            labels = output["labels"].to(torch.int64) - 1

            valid = (
                (scores >= thresh)
                & (labels >= 0)
                & (labels < self.num_classes)
                & (boxes[:, 2] > boxes[:, 0])
                & (boxes[:, 3] > boxes[:, 1])
            )
            boxes = boxes[valid].clone()
            scores = scores[valid].clamp(0.0, 1.0)
            labels = labels[valid]
            if boxes.numel() > 0:
                boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(w))
                boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(h))
                pos_area = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                boxes = boxes[pos_area]
                scores = scores[pos_area]
                labels = labels[pos_area]

            if len(scores) > self.model_config.detections_per_img:
                order = scores.argsort(descending=True)[: self.model_config.detections_per_img]
                boxes = boxes[order]
                scores = scores[order]
                labels = labels[order]

            predictions.append(DetectionPrediction(boxes=boxes, scores=scores, labels=labels))
        return predictions
