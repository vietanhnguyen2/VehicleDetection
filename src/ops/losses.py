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
