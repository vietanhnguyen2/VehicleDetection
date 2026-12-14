"""Detection evaluation and runtime benchmark configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.50 + 0.05 * i, 2) for i in range(10)
)


@dataclass
class EvalConfig:
    """Detection evaluation settings aligned with UA-DETRAC Decisions D4-D6."""

    backend: str = "auto"  # "auto", "coco", "simple"
    iou_thresholds: tuple[float, ...] = DEFAULT_COCO_IOU_THRESHOLDS
    apply_ignore_regions: bool = True
    ignore_overlap_thresh: float = 0.5
    compute_subgroups: bool = True
    max_detections: int = 100
    score_thresh: float | None = None

    def __post_init__(self) -> None:
        if self.score_thresh is not None and (
            isinstance(self.score_thresh, bool) or not 0.0 <= self.score_thresh <= 1.0
        ):
            raise ValueError("evaluation.score_thresh must be in [0, 1] or None")
        self.backend = self.backend.strip().lower()
        if self.backend not in {"auto", "coco", "simple"}:
            raise ValueError("evaluation.backend must be 'auto', 'coco', or 'simple'")
        self.iou_thresholds = tuple(float(t) for t in self.iou_thresholds)
        if not self.iou_thresholds or any(not math.isfinite(t) or not 0.0 < t <= 1.0 for t in self.iou_thresholds):
            raise ValueError("evaluation.iou_thresholds must be non-empty values in (0, 1]")
        if not math.isfinite(self.ignore_overlap_thresh) or not 0.0 < self.ignore_overlap_thresh <= 1.0:
            raise ValueError("evaluation.ignore_overlap_thresh must be in (0, 1]")
        if isinstance(self.max_detections, bool) or self.max_detections <= 0:
            raise ValueError("evaluation.max_detections must be a positive integer")


@dataclass
class BenchmarkConfig:
    """Inference latency, throughput and memory measurement settings."""

    warmup_iters: int = 10
    measure_iters: int = 50
    batch_size: int = 1
    input_size: tuple[int, int] | None = None
    include_postprocess: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.warmup_iters, bool) or self.warmup_iters < 0:
            raise ValueError("benchmark.warmup_iters must be non-negative")
        if isinstance(self.measure_iters, bool) or self.measure_iters <= 0:
            raise ValueError("benchmark.measure_iters must be positive")
        if isinstance(self.batch_size, bool) or self.batch_size <= 0:
            raise ValueError("benchmark.batch_size must be positive")
        if self.input_size is not None:
            if len(self.input_size) != 2:
                raise ValueError("benchmark.input_size must be None or a (height, width) pair")
            h, w = int(self.input_size[0]), int(self.input_size[1])
            if h <= 0 or w <= 0:
                raise ValueError("benchmark.input_size dimensions must be positive")
            self.input_size = (h, w)
