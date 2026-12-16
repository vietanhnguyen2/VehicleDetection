"""Match anchors to canonical XYXY ground-truth boxes by IoU."""

import torch

from src.ops.boxes import box_iou

BACKGROUND = -1
IGNORE = -2


def match_anchors(iou, high_threshold=0.5, low_threshold=0.4, allow_low_quality_matches=True):
    """Return [A] matched GT indices, or BACKGROUND (-1) / IGNORE (-2), from [G, A] IoU.

    Anchors with IoU >= high are foreground, < low background, and in between ignored.
    Low-quality matching additionally keeps, for every GT, the anchors that reach
    that GT's highest IoU, so every box gets at least one positive anchor.
    """
    num_gt, num_anchors = iou.shape
    if num_gt == 0:
        return torch.full((num_anchors,), BACKGROUND, dtype=torch.int64, device=iou.device)

    best_iou, matches = iou.max(dim=0)
    all_matches = matches.clone()
    matches[best_iou < low_threshold] = BACKGROUND
    matches[(best_iou >= low_threshold) & (best_iou < high_threshold)] = IGNORE

    if allow_low_quality_matches:
        # Restore each anchor's own best GT, as in Detectron/Torchvision.
        # A GT that overlaps no anchor at all must not match every zero-IoU anchor.
        best_per_gt = iou.max(dim=1).values
        ties = (iou == best_per_gt[:, None]) & (best_per_gt[:, None] > 0)
        _, anchor_indices = ties.nonzero(as_tuple=True)
        matches[anchor_indices] = all_matches[anchor_indices]
    return matches


class AnchorMatcher:
    """Assign labels and encoded box targets to every anchor of a padded batch."""

    def __init__(
        self,
        num_classes: int,
        box_coder,
        high_threshold: float = 0.5,
        low_threshold: float = 0.4,
        allow_low_quality_matches: bool = True,
    ) -> None:
        """Set IoU thresholds and the coder used for regression targets."""
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if not 0 <= low_threshold <= high_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= low_threshold <= high_threshold <= 1")
        self.num_classes = num_classes
        self.box_coder = box_coder
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.allow_low_quality_matches = bool(allow_low_quality_matches)

    @torch.no_grad()
    def __call__(self, anchors, targets):
        """Return labels (1..C fg, 0 bg, -1 ignored) and encoded targets for [A] anchors."""
        device = anchors.device
        batch_size = len(targets)
        labels = torch.zeros((batch_size, len(anchors)), dtype=torch.int64, device=device)
        regression = torch.zeros((batch_size, len(anchors), 4), device=device)

        for image_index, target in enumerate(targets):
            boxes = target["boxes"].to(device=device, dtype=torch.float32)
            gt_labels = target["labels"].to(device=device)
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("boxes must have shape [G, 4]")
            if gt_labels.shape != (len(boxes),) or gt_labels.dtype != torch.int64:
                raise ValueError("labels must be int64 [G] matching boxes")
            if not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
                raise ValueError("boxes must be finite XYXY boxes with positive size")
            if ((gt_labels < 0) | (gt_labels >= self.num_classes)).any():
                raise ValueError("labels must be zero-based foreground class IDs")

            matches = match_anchors(
                box_iou(boxes, anchors),
                self.high_threshold,
                self.low_threshold,
                self.allow_low_quality_matches,
            )
            positive = matches >= 0
            image_labels = labels[image_index]
            image_labels[matches == IGNORE] = -1
            # Only internal loss labels reserve zero for background.
            image_labels[positive] = gt_labels[matches[positive]] + 1
            regression[image_index][positive] = self.box_coder.encode(
                boxes[matches[positive]], anchors[positive]
            )

        return {
            "labels": labels,
            "regression": regression,
            "positive_mask": labels > 0,
        }
