"""RPN and RoI head losses for Faster R-CNN."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from src.ops.anchors import BoxCoder
from src.training.faster_rcnn.box_sampling import match_boxes, sample_boxes

# (logits [A], deltas [A, 4], anchors [A, 4], valid [A]) for one image and pyramid level.
RPNLevel = tuple[Tensor, Tensor, Tensor, Tensor]


class RPNLoss:
    """Objectness BCE and smooth L1 on 256 sampled anchors per image (half positive at most).

    Anchors with IoU >= 0.7 are positive, < 0.3 background, and the best anchor for
    each ground-truth box is also positive. Both terms are divided by the number of
    sampled anchors in the batch.
    """

    def __init__(
        self,
        box_coder: BoxCoder,
        *,
        foreground_iou: float = 0.7,
        background_iou: float = 0.3,
        batch_size_per_image: int = 256,
        positive_fraction: float = 0.5,
        smooth_l1_beta: float = 1 / 9,
    ) -> None:
        """Set the RPN box coder, IoU thresholds, sample budget and smooth L1 beta."""
        self.box_coder = box_coder
        self.foreground_iou = foreground_iou
        self.background_iou = background_iou
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.smooth_l1_beta = smooth_l1_beta

    def _image_terms(self, levels: Sequence[RPNLevel], gt_boxes: Tensor) -> tuple[Tensor, Tensor, int]:
        scores, deltas, anchors, valid = map(torch.cat, zip(*levels))
        scores, deltas, anchors = scores[valid], deltas[valid], anchors[valid]
        matches, labels = match_boxes(
            anchors, gt_boxes, foreground_iou=self.foreground_iou,
            background_iou=self.background_iou, keep_best=True,
        )
        positive, negative = sample_boxes(labels, self.batch_size_per_image, self.positive_fraction)
        sampled = torch.cat((positive, negative))
        objectness = F.binary_cross_entropy_with_logits(
            scores[sampled].float(), labels[sampled].float(), reduction="sum"
        )
        box_targets = self.box_coder.encode(gt_boxes[matches[positive]], anchors[positive])
        regression = F.smooth_l1_loss(
            deltas[positive].float(), box_targets, beta=self.smooth_l1_beta, reduction="sum"
        )
        return objectness, regression, len(sampled)

    def __call__(
        self, levels_per_image: Sequence[Sequence[RPNLevel]], gt_boxes: Sequence[Tensor],
    ) -> dict[str, Tensor]:
        """Return `loss_objectness` and `loss_rpn_box_reg` for the batch."""
        objectness, regression, sampled_total = [], [], 0
        for levels, boxes in zip(levels_per_image, gt_boxes):
            image_objectness, image_regression, sampled = self._image_terms(levels, boxes)
            objectness.append(image_objectness)
            regression.append(image_regression)
            sampled_total += sampled
        normalizer = max(sampled_total, 1)
        return {
            "loss_objectness": torch.stack(objectness).sum() / normalizer,
            "loss_rpn_box_reg": torch.stack(regression).sum() / normalizer,
        }


class RoIBoxLoss:
    """Cross-entropy over sampled RoIs and smooth L1 on the matched class of positives.

    Both terms are divided by the number of sampled RoIs in the batch.
    """

    def __init__(self, smooth_l1_beta: float = 1 / 9) -> None:
        """Set the smooth L1 beta."""
        self.smooth_l1_beta = smooth_l1_beta

    def __call__(
        self, class_logits: Tensor, box_deltas: Tensor, labels: Tensor, box_targets: Tensor,
    ) -> dict[str, Tensor]:
        """Return `loss_classifier` and `loss_box_reg`."""
        positive = torch.where(labels > 0)[0]
        normalizer = max(len(labels), 1)
        return {
            "loss_classifier": F.cross_entropy(class_logits.float(), labels, reduction="sum") / normalizer,
            "loss_box_reg": F.smooth_l1_loss(
                box_deltas[positive, labels[positive]].float(), box_targets,
                beta=self.smooth_l1_beta, reduction="sum",
            ) / normalizer,
        }
