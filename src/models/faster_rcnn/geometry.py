"""Anchor grids, XYXY geometry and sampling for the two-stage detector."""

import math

import torch
from torch import Tensor

from src.ops.boxes import box_iou

STRIDES = (4, 8, 16, 32, 64)
ANCHOR_SIZES = {
    "standard": (32, 64, 128, 256, 512),
    "small": (24, 48, 96, 192, 384),
}
RPN_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
ROI_WEIGHTS = (10.0, 10.0, 5.0, 5.0)


def anchor_grid(
    height: int, width: int, stride: int, size: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Generate location-major anchors, using height/width ratios."""
    ratios = torch.tensor((0.5, 1.0, 2.0), device=device, dtype=torch.float32).sqrt()
    half_sizes = (torch.stack((size / ratios, size * ratios), dim=1) * 0.5).round()
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) * stride,
        torch.arange(width, device=device, dtype=torch.float32) * stride,
        indexing="ij",
    )
    centers = torch.stack((x, y), dim=-1).reshape(-1, 2).repeat_interleave(3, dim=0)
    offsets = half_sizes.repeat(height * width, 1)
    return torch.cat((centers - offsets, centers + offsets), dim=-1), centers


def encode_boxes(reference: Tensor, target: Tensor, weights: tuple[float, ...]) -> Tensor:
    reference, target = reference.float(), target.float()
    ref_size = reference[..., 2:] - reference[..., :2]
    target_size = target[..., 2:] - target[..., :2]
    ref_center = reference[..., :2] + ref_size * 0.5
    target_center = target[..., :2] + target_size * 0.5
    return torch.cat(
        ((target_center - ref_center) / ref_size, (target_size / ref_size).log()), dim=-1
    ) * reference.new_tensor(weights)


def decode_boxes(reference: Tensor, deltas: Tensor, weights: tuple[float, ...]) -> Tensor:
    """Decode deltas, allowing broadcasting over foreground classes."""
    reference = reference.float()
    deltas = deltas.float() / reference.new_tensor(weights)
    ref_size = reference[..., 2:] - reference[..., :2]
    center = reference[..., :2] + ref_size * (0.5 + deltas[..., :2])
    half = ref_size * deltas[..., 2:].clamp(max=math.log(1000.0 / 16)).exp() * 0.5
    return torch.cat((center - half, center + half), dim=-1)


def clip_boxes(boxes: Tensor, image_size: tuple[int, int]) -> Tensor:
    height, width = image_size
    limit = boxes.new_tensor((width, height, width, height))
    return torch.minimum(boxes.clamp_min(0), limit)


def usable_boxes(boxes: Tensor, minimum: float = 0.0) -> Tensor:
    sides = boxes[..., 2:] - boxes[..., :2]
    return torch.isfinite(boxes).all(dim=-1) & (sides > 0).all(dim=-1) & (
        sides >= minimum
    ).all(dim=-1)


@torch.no_grad()
def match_boxes(
    boxes: Tensor,
    targets: Tensor,
    *,
    foreground_iou: float,
    background_iou: float,
    keep_best: bool = False,
) -> tuple[Tensor, Tensor]:
    """Match candidates and label them 1 (positive), 0 (background) or -1 (ignore)."""
    matched = torch.zeros(len(boxes), device=boxes.device, dtype=torch.long)
    labels = torch.zeros_like(matched)
    if not len(targets) or not len(boxes):
        return matched, labels

    best_quality = targets.new_zeros(len(targets))
    best_box = matched.new_zeros(len(targets))
    # Bound the temporary IoU matrix for dense P2 anchors and crowded frames.
    for start in range(0, len(boxes), 8192):
        part = boxes[start : start + 8192]
        ious = box_iou(targets.float(), part.float())
        quality, indices = ious.max(dim=0)
        matched[start : start + len(part)] = indices
        labels[start : start + len(part)] = torch.where(
            quality >= foreground_iou, 1, torch.where(quality < background_iou, 0, -1)
        )
        if keep_best:
            quality, indices = ious.max(dim=1)
            improved = quality > best_quality
            best_quality = torch.maximum(best_quality, quality)
            best_box = torch.where(improved, indices + start, best_box)

    if keep_best:
        labels[best_box[best_quality > 0]] = 1
    return matched, labels


def sample_boxes(labels: Tensor, total: int, positive_fraction: float) -> tuple[Tensor, Tensor]:
    """Sample positives and then fill the remaining budget with background."""
    positive = torch.where(labels > 0)[0]
    negative = torch.where(labels == 0)[0]
    positive = positive[torch.randperm(len(positive), device=labels.device)][: int(total * positive_fraction)]
    negative = negative[torch.randperm(len(negative), device=labels.device)][: total - len(positive)]
    return positive, negative
