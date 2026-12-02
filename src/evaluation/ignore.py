"""UA-DETRAC Decision D6 ignore-region geometry and filtering rules.

Official UA-DETRAC rule (`dropDetections.m`): drop predicted boxes with >= 50%
of their area inside the union of `ignored_regions`. Under Decision D6
(`docs/dataset.md`), GT boxes with >= 50% area inside `ignored_regions` are also
marked as ignored so they neither count as FN nor turn matched detections into FP.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.data.contracts import DetectionPrediction


def _union_covered_area_single(box: Tensor, regions: Tensor) -> float:
    """Exact area of `box` covered by the union of axis-aligned `regions` (xyxy)."""
    bx1, by1, bx2, by2 = (float(v) for v in box.tolist())
    if bx2 <= bx1 or by2 <= by1:
        return 0.0

    # Clip all ignore regions to `box` and discard empty intersections.
    rx1 = regions[:, 0].clamp(min=bx1, max=bx2)
    ry1 = regions[:, 1].clamp(min=by1, max=by2)
    rx2 = regions[:, 2].clamp(min=bx1, max=bx2)
    ry2 = regions[:, 3].clamp(min=by1, max=by2)
    valid = (rx2 > rx1) & (ry2 > ry1)
    if not bool(valid.any().item()):
        return 0.0

    cx1 = rx1[valid].tolist()
    cy1 = ry1[valid].tolist()
    cx2 = rx2[valid].tolist()
    cy2 = ry2[valid].tolist()
    if len(cx1) == 1:
        return (cx2[0] - cx1[0]) * (cy2[0] - cy1[0])

    # Exact coordinate-compression union over clipped rectangles.
    xs = sorted(set(cx1 + cx2))
    ys = sorted(set(cy1 + cy2))
    rects = list(zip(cx1, cy1, cx2, cy2))
    covered = 0.0
    for i in range(len(xs) - 1):
        x_mid = 0.5 * (xs[i] + xs[i + 1])
        dx = xs[i + 1] - xs[i]
        for j in range(len(ys) - 1):
            y_mid = 0.5 * (ys[j] + ys[j + 1])
            if any(x0 <= x_mid <= x1 and y0 <= y_mid <= y1 for x0, y0, x1, y1 in rects):
                covered += dx * (ys[j + 1] - ys[j])
    return covered


def box_ignore_fraction(boxes: Tensor, ignored_regions: Tensor | None) -> Tensor:
    """Return fraction in [0, 1] of each box's area covered by the union of ignored_regions."""
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=boxes.device)
    if ignored_regions is None or ignored_regions.numel() == 0:
        return torch.zeros((boxes.shape[0],), dtype=torch.float32, device=boxes.device)

    regions = ignored_regions.to(device="cpu", dtype=torch.float32)
    boxes_cpu = boxes.detach().to(device="cpu", dtype=torch.float32)
    areas = ((boxes_cpu[:, 2] - boxes_cpu[:, 0]).clamp(min=0.0) * (boxes_cpu[:, 3] - boxes_cpu[:, 1]).clamp(min=0.0))

    fractions = torch.zeros((boxes_cpu.shape[0],), dtype=torch.float32)
    for idx in range(boxes_cpu.shape[0]):
        area = float(areas[idx].item())
        if area <= 0.0:
            continue
        covered = _union_covered_area_single(boxes_cpu[idx], regions)
        fractions[idx] = min(1.0, max(0.0, covered / area))
    return fractions.to(device=boxes.device)


def filter_ignored_detections(
    prediction: DetectionPrediction,
    ignored_regions: Tensor | None,
    *,
    threshold: float = 0.5,
) -> DetectionPrediction:
    """Drop detections whose overlap fraction with ignored_regions is >= threshold."""
    if ignored_regions is None or ignored_regions.numel() == 0 or len(prediction.boxes) == 0:
        return prediction
    fractions = box_ignore_fraction(prediction.boxes, ignored_regions)
    keep = fractions < threshold
    return DetectionPrediction(
        boxes=prediction.boxes[keep],
        scores=prediction.scores[keep],
        labels=prediction.labels[keep],
    )


def mark_ignored_ground_truth(
    boxes: Tensor,
    ignored_regions: Tensor | None,
    *,
    existing_ignored: Tensor | None = None,
    threshold: float = 0.5,
) -> Tensor:
    """Return boolean mask [N] marking GT boxes that should be ignored during evaluation."""
    mask = (
        existing_ignored.to(device=boxes.device, dtype=torch.bool).clone()
        if existing_ignored is not None
        else torch.zeros((boxes.shape[0],), dtype=torch.bool, device=boxes.device)
    )
    if ignored_regions is not None and ignored_regions.numel() > 0 and boxes.shape[0] > 0:
        fractions = box_ignore_fraction(boxes, ignored_regions)
        mask |= fractions >= threshold
    return mask
