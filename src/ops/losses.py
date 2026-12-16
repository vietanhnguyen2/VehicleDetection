"""Detector-neutral loss functions shared by local detector implementations."""

import torch
from torch.nn import functional as F


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Return focal loss for each binary class prediction."""
    logits = logits.float()
    targets = targets.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    p_t = targets * probability + (1 - targets) * (1 - probability)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    return alpha_t * (1 - p_t).pow(gamma) * bce


def giou_loss_xyxy(prediction, target, eps=1e-7):
    """Return per-box GIoU loss for matched [N, 4] XYXY boxes."""
    prediction, target = prediction.float(), target.float()
    top_left = torch.maximum(prediction[:, :2], target[:, :2])
    bottom_right = torch.minimum(prediction[:, 2:], target[:, 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]

    pred_size = (prediction[:, 2:] - prediction[:, :2]).clamp_min(0)
    target_size = (target[:, 2:] - target[:, :2]).clamp_min(0)
    union = pred_size.prod(dim=-1) + target_size.prod(dim=-1) - intersection
    iou = intersection / union.clamp_min(eps)

    # The smallest enclosing box penalizes predictions that do not overlap.
    enclosing_size = (
        torch.maximum(prediction[:, 2:], target[:, 2:])
        - torch.minimum(prediction[:, :2], target[:, :2])
    ).clamp_min(0)
    enclosing_area = enclosing_size[:, 0] * enclosing_size[:, 1]
    giou = iou - (enclosing_area - union) / enclosing_area.clamp_min(eps)
    return 1 - giou


def nwd_loss_xyxy(prediction, target, constant=12.8, eps=1e-7):
    """Return per-box Normalized Wasserstein Distance loss (1 - NWD) for [N, 4] XYXY boxes.

    Models each box (cx, cy, w, h) as a 2D Gaussian and computes
    NWD = exp(-sqrt(W2^2) / constant), staying smooth and informative for tiny objects
    even when IoU collapses or boxes do not overlap (Wang et al., 2021).
    """
    if isinstance(constant, bool) or constant <= 0:
        raise ValueError("constant must be a positive number")
    prediction, target = prediction.float(), target.float()
    pred_center = (prediction[:, :2] + prediction[:, 2:]) * 0.5
    target_center = (target[:, :2] + target[:, 2:]) * 0.5
    pred_size = (prediction[:, 2:] - prediction[:, :2]).clamp_min(0)
    target_size = (target[:, 2:] - target[:, :2]).clamp_min(0)

    center_sq = (pred_center - target_center).pow(2).sum(dim=-1)
    size_sq = (pred_size - target_size).pow(2).sum(dim=-1) * 0.25
    wasserstein = torch.sqrt(center_sq + size_sq + eps)
    return 1.0 - torch.exp(-wasserstein / float(constant))
