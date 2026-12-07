"""RetinaNet focal classification loss and anchor box regression loss."""

import torch
from torch import nn
from torch.nn import functional as F

from src.ops.losses import giou_loss_xyxy, sigmoid_focal_loss

LEVEL_NAMES = ("p3", "p4", "p5", "p6", "p7")
BOX_LOSSES = ("smooth_l1", "l1", "giou")


def flatten_predictions(predictions, num_classes):
    """Flatten P3-P7 to [B, A_total, K] logits and [B, A_total, 4] deltas.

    The order is level, row, column, then anchor, matching AnchorGenerator.
    """
    class_logits, box_deltas = predictions
    batch_size = class_logits["p3"].shape[0]
    flat_logits, flat_deltas = [], []
    for name in LEVEL_NAMES:
        cls, box = class_logits[name], box_deltas[name]
        height, width = cls.shape[-2:]
        if cls.ndim != 4 or cls.shape[1] % num_classes:
            raise ValueError("class logits must have shape [B, A*K, H, W]")
        num_anchors = cls.shape[1] // num_classes
        if box.shape != (batch_size, num_anchors * 4, height, width):
            raise ValueError("box deltas must have shape [B, A*4, H, W] matching class logits")
        flat_logits.append(
            cls.view(batch_size, num_anchors, num_classes, height, width)
            .permute(0, 3, 4, 1, 2)
            .reshape(batch_size, -1, num_classes)
        )
        flat_deltas.append(
            box.view(batch_size, num_anchors, 4, height, width)
            .permute(0, 3, 4, 1, 2)
            .reshape(batch_size, -1, 4)
        )
    return torch.cat(flat_logits, dim=1), torch.cat(flat_deltas, dim=1)


class RetinaNetLoss(nn.Module):
    """Return focal and box losses, both normalized by the batch's positive anchors."""

    def __init__(
        self,
        num_classes,
        box_coder,
        alpha=0.25,
        gamma=2.0,
        box_loss="smooth_l1",
        smooth_l1_beta=1.0 / 9,
    ):
        """Set focal loss weights and the box regression loss type."""
        super().__init__()
        if not 0 <= alpha <= 1 or gamma < 0:
            raise ValueError("alpha must be in [0, 1] and gamma must be nonnegative")
        if box_loss not in BOX_LOSSES:
            raise ValueError(f"box_loss must be one of {BOX_LOSSES}")
        if smooth_l1_beta < 0:
            raise ValueError("smooth_l1_beta must be nonnegative")
        self.num_classes = num_classes
        self.box_coder = box_coder
        self.alpha = alpha
        self.gamma = gamma
        self.box_loss = box_loss
        self.smooth_l1_beta = smooth_l1_beta

    def forward(self, predictions, assigned_targets, anchors):
        """Match flattened predictions to assigned targets and return two scalar losses."""
        logits, deltas = flatten_predictions(predictions, self.num_classes)
        labels = assigned_targets["labels"]
        positive_mask = assigned_targets["positive_mask"]
        target_regression = assigned_targets["regression"]
        if labels.shape != logits.shape[:2] or labels.dtype != torch.int64:
            raise ValueError("labels must be int64 [B, A] matching predictions")
        if target_regression.shape != deltas.shape or anchors.shape != (logits.shape[1], 4):
            raise ValueError("regression targets and anchors must match prediction shapes")
        if (labels < -1).any() or (labels > self.num_classes).any():
            raise ValueError("labels must be -1 (ignore), 0 (background), or 1..C")

        normalizer = positive_mask.sum().clamp_min(1)

        # Ignored anchors (IoU between thresholds) give no classification signal.
        valid = labels >= 0
        valid_logits = logits[valid].float()
        valid_labels = labels[valid]
        binary_targets = torch.zeros_like(valid_logits)
        positive_rows = (valid_labels > 0).nonzero(as_tuple=True)[0]
        binary_targets[positive_rows, valid_labels[positive_rows] - 1] = 1
        classification = sigmoid_focal_loss(
            valid_logits, binary_targets, self.alpha, self.gamma
        ).sum() / normalizer

        pred = deltas[positive_mask].float()
        target = target_regression[positive_mask].float()
        if self.box_loss == "smooth_l1":
            box = F.smooth_l1_loss(pred, target, beta=self.smooth_l1_beta, reduction="sum")
        elif self.box_loss == "l1":
            box = F.l1_loss(pred, target, reduction="sum")
        else:
            positive_anchors = anchors[None].expand(len(labels), -1, -1)[positive_mask]
            box = giou_loss_xyxy(
                self.box_coder.decode(pred, positive_anchors),
                self.box_coder.decode(target, positive_anchors),
            ).sum()
        return {"classification": classification, "regression": box / normalizer}
