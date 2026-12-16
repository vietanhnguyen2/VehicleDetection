"""RPN and RoI head losses for Faster R-CNN."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from src.ops.anchors import BoxCoder
from src.ops.losses import giou_loss_xyxy, nwd_loss_xyxy
from src.training.faster_rcnn.box_sampling import match_boxes, sample_boxes

ROI_BOX_LOSSES = ("smooth_l1", "giou", "giou_nwd")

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
    """Cross-entropy over sampled RoIs and box regression on the matched class of positives.

    Supports paper default `smooth_l1` on encoded deltas as well as decoded-box `giou`
    and hybrid `giou_nwd` (GIoU + Normalized Wasserstein Distance) for small objects.
    Both terms are divided by the number of sampled RoIs in the batch.
    """

    def __init__(
        self,
        smooth_l1_beta: float = 1 / 9,
        *,
        box_loss: str = "smooth_l1",
        box_coder: BoxCoder | None = None,
        nwd_weight: float = 0.5,
        nwd_constant: float = 12.8,
        box_loss_weight: float = 1.0,
    ) -> None:
        """Set box regression loss type, smooth L1 beta and optional GIoU/NWD parameters."""
        if box_loss not in ROI_BOX_LOSSES:
            raise ValueError(f"box_loss must be one of {ROI_BOX_LOSSES}")
        if box_loss != "smooth_l1" and box_coder is None:
            raise ValueError(f"box_coder is required when box_loss={box_loss!r}")
        if not 0.0 <= nwd_weight <= 1.0:
            raise ValueError("nwd_weight must be between 0 and 1")
        if nwd_constant <= 0:
            raise ValueError("nwd_constant must be positive")
        if box_loss_weight <= 0:
            raise ValueError("box_loss_weight must be positive")
        self.smooth_l1_beta = smooth_l1_beta
        self.box_loss = box_loss
        self.box_coder = box_coder
        self.nwd_weight = float(nwd_weight)
        self.nwd_constant = float(nwd_constant)
        self.box_loss_weight = float(box_loss_weight)

    def __call__(
        self,
        class_logits: Tensor,
        box_deltas: Tensor,
        labels: Tensor,
        box_targets: Tensor,
        proposals: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return `loss_classifier` and `loss_box_reg`."""
        positive = torch.where(labels > 0)[0]
        normalizer = max(len(labels), 1)
        loss_classifier = F.cross_entropy(class_logits.float(), labels, reduction="sum") / normalizer

        pos_deltas = box_deltas[positive, labels[positive]].float()
        if self.box_loss == "smooth_l1":
            loss_box_reg = (
                F.smooth_l1_loss(
                    pos_deltas, box_targets, beta=self.smooth_l1_beta, reduction="sum"
                )
                / normalizer
            )
        else:
            if proposals is None or len(proposals) != len(labels):
                raise ValueError("proposals matching labels are required for decoded box losses")
            if len(positive) == 0:
                loss_box_reg = box_deltas.sum().float() * 0.0
            else:
                pos_proposals = proposals[positive].float()
                pred_boxes = self.box_coder.decode(pos_deltas, pos_proposals)
                gt_boxes = self.box_coder.decode(box_targets.float(), pos_proposals)
                per_box = giou_loss_xyxy(pred_boxes, gt_boxes)
                if self.box_loss == "giou_nwd":
                    nwd = nwd_loss_xyxy(pred_boxes, gt_boxes, constant=self.nwd_constant)
                    per_box = (1.0 - self.nwd_weight) * per_box + self.nwd_weight * nwd
                loss_box_reg = self.box_loss_weight * per_box.sum() / normalizer

        return {
            "loss_classifier": loss_classifier,
            "loss_box_reg": loss_box_reg,
        }
