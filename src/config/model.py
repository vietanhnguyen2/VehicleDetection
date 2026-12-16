"""Model configuration shared across detector families."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

DEFAULT_CLASS_NAMES: tuple[str, ...] = ("car", "bus", "van", "others")


@dataclass
class ModelConfig:
    """Detector-neutral model specification plus architecture-specific extras."""

    architecture: str = "dummy"
    variant: str = "default"
    num_classes: int = 4
    class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES
    pretrained: bool = True
    pretrained_backbone: bool = True
    weights: str | None = None
    trainable_backbone_layers: int | None = None
    input_size: tuple[int, int] = (540, 960)  # (height, width)
    min_size: int = 640
    max_size: int = 1066
    score_thresh: float = 0.05
    nms_thresh: float = 0.6
    detections_per_img: int = 100
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.architecture, str) or not self.architecture.strip():
            raise ValueError("model.architecture must be a non-empty string")
        self.architecture = self.architecture.strip().lower()
        if not isinstance(self.variant, str) or not self.variant.strip():
            raise ValueError("model.variant must be a non-empty string")
        self.variant = self.variant.strip()

        self.class_names = tuple(str(name) for name in self.class_names)
        if not self.class_names or any(not name.strip() for name in self.class_names):
            raise ValueError("model.class_names must contain non-empty names")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("model.class_names must not contain duplicates")
        if isinstance(self.num_classes, bool) or self.num_classes != len(self.class_names):
            raise ValueError("model.num_classes must match len(model.class_names)")

        if isinstance(self.weights, str) and self.weights.strip().lower() in {"", "none"}:
            self.weights = None

        if self.trainable_backbone_layers is not None:
            if (
                isinstance(self.trainable_backbone_layers, bool)
                or not isinstance(self.trainable_backbone_layers, int)
                or not 0 <= self.trainable_backbone_layers <= 5
            ):
                raise ValueError("model.trainable_backbone_layers must be None or in [0, 5]")

        if len(self.input_size) != 2:
            raise ValueError("model.input_size must be a (height, width) pair")
        h, w = int(self.input_size[0]), int(self.input_size[1])
        if h <= 0 or w <= 0:
            raise ValueError("model.input_size dimensions must be positive")
        self.input_size = (h, w)

        if self.min_size <= 0 or self.max_size < self.min_size:
            raise ValueError("model.min_size must be positive and <= model.max_size")
        if not math.isfinite(self.score_thresh) or not 0.0 <= self.score_thresh <= 1.0:
            raise ValueError("model.score_thresh must be in [0, 1]")
        if not math.isfinite(self.nms_thresh) or not 0.0 <= self.nms_thresh <= 1.0:
            raise ValueError("model.nms_thresh must be in [0, 1]")
        if isinstance(self.detections_per_img, bool) or self.detections_per_img <= 0:
            raise ValueError("model.detections_per_img must be a positive integer")
        if not isinstance(self.extra, dict):
            raise ValueError("model.extra must be a dictionary")
