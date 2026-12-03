"""Canonical data and model contracts shared across all detector architectures.

Every dataset adapter emits images in RGB [0, 1] float tensors and targets with:
  - boxes:         FloatTensor[N, 4] in original image pixel xyxy coordinates
  - labels:        Int64Tensor[N] in contiguous 0-based class IDs 0..C-1
  - image_id:      int
  - original_size: (height, width)

Every detector adapter consumes those canonical inputs and returns:
  - TrainStepOutput in training mode (scalar total_loss + named loss components)
  - list[DetectionPrediction] in inference/eval mode (xyxy pixel boxes, scores, 0..C-1 labels)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

TargetDict = dict[str, Any]


@dataclass(frozen=True)
class DetectionPrediction:
    """Standardized post-processed detections for a single image."""

    boxes: Tensor   # [K, 4] float, xyxy in original image coordinates
    scores: Tensor  # [K] float, in [0, 1]
    labels: Tensor  # [K] int64, contiguous class IDs in 0..C-1

    def __post_init__(self) -> None:
        if not isinstance(self.boxes, Tensor) or self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise ValueError("prediction.boxes must be a Tensor with shape [K, 4]")
        if not self.boxes.is_floating_point():
            raise ValueError("prediction.boxes must be a floating-point Tensor")
        num_dets = self.boxes.shape[0]
        if not isinstance(self.scores, Tensor) or self.scores.shape != (num_dets,):
            raise ValueError("prediction.scores must be a Tensor with shape [K]")
        if not self.scores.is_floating_point():
            raise ValueError("prediction.scores must be a floating-point Tensor")
        if not isinstance(self.labels, Tensor) or self.labels.shape != (num_dets,):
            raise ValueError("prediction.labels must be a Tensor with shape [K]")
        if self.labels.dtype != torch.int64:
            raise ValueError("prediction.labels must have dtype torch.int64")

    def to(self, device: torch.device | str) -> DetectionPrediction:
        return DetectionPrediction(
            boxes=self.boxes.to(device),
            scores=self.scores.to(device),
            labels=self.labels.to(device),
        )

    def cpu(self) -> DetectionPrediction:
        return DetectionPrediction(
            boxes=self.boxes.detach().cpu(),
            scores=self.scores.detach().cpu(),
            labels=self.labels.detach().cpu(),
        )

    def as_dict(self) -> dict[str, Tensor]:
        return {"boxes": self.boxes, "scores": self.scores, "labels": self.labels}


@dataclass(frozen=True)
class TrainStepOutput:
    """Detector-neutral loss payload returned by BaseDetectorAdapter.compute_loss()."""

    total_loss: Tensor
    losses: dict[str, Tensor]
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.total_loss, Tensor) or self.total_loss.ndim != 0:
            raise ValueError("TrainStepOutput.total_loss must be a scalar Tensor")
        if not isinstance(self.losses, dict) or not self.losses:
            raise ValueError("TrainStepOutput.losses must be a non-empty dict of scalar Tensors")
        for name, value in self.losses.items():
            if not isinstance(value, Tensor) or value.ndim != 0:
                raise ValueError(f"TrainStepOutput.losses[{name!r}] must be a scalar Tensor")


@dataclass(frozen=True)
class ModelProfile:
    """Static architecture metadata reported for benchmark tables and run artifacts."""

    architecture: str
    variant: str
    num_classes: int
    class_names: tuple[str, ...]
    total_params: int
    trainable_params: int
    param_memory_mb: float
    input_size: tuple[int, int]


def validate_images(images: Sequence[Tensor]) -> list[Tensor]:
    """Validate canonical image inputs: non-empty sequence of [3, H, W] float tensors."""
    image_list = list(images)
    if not image_list:
        raise ValueError("images must contain at least one image")
    for idx, image in enumerate(image_list):
        if (
            not isinstance(image, Tensor)
            or image.ndim != 3
            or image.shape[0] != 3
            or min(image.shape[-2:]) <= 0
        ):
            raise ValueError(f"images[{idx}] must be a [3, H, W] Tensor with positive H and W")
        if not image.is_floating_point():
            raise ValueError(f"images[{idx}] must be a floating-point Tensor in [0, 1]")
    return image_list


def validate_targets(
    targets: Sequence[Mapping[str, Any]],
    *,
    num_classes: int | None = None,
) -> list[TargetDict]:
    """Validate canonical target dictionaries before forwarding into any adapter."""
    target_list = [dict(t) for t in targets]
    for idx, target in enumerate(target_list):
        for key in ("boxes", "labels", "image_id", "original_size"):
            if key not in target:
                raise ValueError(f"targets[{idx}] is missing required key {key!r}")
        boxes = target["boxes"]
        labels = target["labels"]
        if not isinstance(boxes, Tensor) or boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"targets[{idx}]['boxes'] must have shape [N, 4]")
        if not boxes.is_floating_point():
            raise ValueError(f"targets[{idx}]['boxes'] must be floating point")
        if not isinstance(labels, Tensor) or labels.shape != (boxes.shape[0],):
            raise ValueError(f"targets[{idx}]['labels'] must have shape [N] matching boxes")
        if labels.dtype != torch.int64:
            raise ValueError(f"targets[{idx}]['labels'] must have dtype torch.int64")
        if boxes.shape[0] > 0:
            if bool((boxes[:, 2:] <= boxes[:, :2]).any().item()):
                raise ValueError(f"targets[{idx}]['boxes'] must satisfy x2 > x1 and y2 > y1")
            if num_classes is not None and bool(
                ((labels < 0) | (labels >= num_classes)).any().item()
            ):
                raise ValueError(
                    f"targets[{idx}]['labels'] must be contiguous 0-based IDs in [0, {num_classes - 1}]"
                )
        orig = target["original_size"]
        if len(orig) != 2 or int(orig[0]) <= 0 or int(orig[1]) <= 0:
            raise ValueError(f"targets[{idx}]['original_size'] must be positive (height, width)")
    return target_list


def move_targets_to_device(
    targets: Sequence[Mapping[str, Any]],
    device: torch.device | str,
) -> list[TargetDict]:
    """Move tensor fields in each target dict to `device`, preserving non-tensor metadata."""
    moved: list[TargetDict] = []
    for target in targets:
        moved.append(
            {
                key: (value.to(device) if isinstance(value, Tensor) else value)
                for key, value in target.items()
            }
        )
    return moved
