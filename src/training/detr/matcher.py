"""Hungarian matching between DETR queries and ground-truth boxes."""

from __future__ import annotations

import torch
from torch import Tensor

from src.data.contracts import TargetDict
from src.ops.boxes import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher:
    """Assign at most one query to each target by minimizing class, L1 and GIoU costs.

    Boxes are normalized center-size [0, 1] values. Default weights follow the DETR
    paper (class 1, L1 5, GIoU 2).
    """

    def __init__(
        self, class_weight: float = 1.0, l1_weight: float = 5.0, giou_weight: float = 2.0,
    ) -> None:
        """Set the weight of each matching cost term."""
        if min(class_weight, l1_weight, giou_weight) < 0:
            raise ValueError("matching cost weights must be nonnegative")
        self.class_weight = class_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight

    @torch.no_grad()
    def __call__(self, logits: Tensor, boxes: Tensor, target: TargetDict) -> tuple[Tensor, Tensor]:
        """Return matched (query_indices, target_indices) for one image."""
        # SciPy is only needed during training; keep importing detectors free of it.
        from scipy.optimize import linear_sum_assignment

        labels, target_boxes = target["labels"], target["boxes"]
        if labels.numel() == 0:
            empty = labels.new_empty((0,))
            return empty, empty

        class_cost = -logits.softmax(dim=-1)[:, labels]
        box_cost = torch.cdist(boxes, target_boxes, p=1)
        giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes))
        cost = self.class_weight * class_cost + self.l1_weight * box_cost - self.giou_weight * giou
        query_indices, target_indices = linear_sum_assignment(cost.cpu().numpy())
        return (
            torch.as_tensor(query_indices, device=labels.device),
            torch.as_tensor(target_indices, device=labels.device),
        )
