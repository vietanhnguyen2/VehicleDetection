"""Match anchors or proposals to ground truth and sample fixed-size training batches."""

from __future__ import annotations

import torch
from torch import Tensor

from src.data.contracts import TargetDict
from src.ops.anchors import BoxCoder
from src.ops.boxes import box_iou

# Bound the temporary IoU matrix for dense P2 anchors and crowded frames.
_IOU_CHUNK = 8192


@torch.no_grad()
def match_boxes(
    boxes: Tensor,
    targets: Tensor,
    *,
    foreground_iou: float,
    background_iou: float,
    keep_best: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return the best target per box and labels 1 (positive), 0 (background) or -1 (ignore).

    With `keep_best`, the box with the highest IoU for each target becomes positive
    even below `foreground_iou` (as in the RPN of the paper).
    """
    matched = torch.zeros(len(boxes), device=boxes.device, dtype=torch.long)
    labels = torch.zeros_like(matched)
    if not len(targets) or not len(boxes):
        return matched, labels

    best_quality = targets.new_zeros(len(targets))
    best_box = matched.new_zeros(len(targets))
    for start in range(0, len(boxes), _IOU_CHUNK):
        part = boxes[start : start + _IOU_CHUNK]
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
    """Randomly sample positives up to their share, then fill the budget with background."""
    positive = torch.where(labels > 0)[0]
    negative = torch.where(labels == 0)[0]
    positive = positive[torch.randperm(len(positive), device=labels.device)][: int(total * positive_fraction)]
    negative = negative[torch.randperm(len(negative), device=labels.device)][: total - len(positive)]
    return positive, negative


class RoISampler:
    """Pick 512 RoIs per image (25% positive at IoU >= 0.5) from proposals plus ground truth."""

    def __init__(
        self,
        box_coder: BoxCoder,
        *,
        batch_size_per_image: int = 512,
        positive_fraction: float = 0.25,
        iou_threshold: float = 0.5,
    ) -> None:
        """Set the RoI box coder, sample budget, positive share and IoU threshold."""
        self.box_coder = box_coder
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.iou_threshold = iou_threshold

    @torch.no_grad()
    def __call__(
        self, proposals: list[Tensor], targets: list[TargetDict],
    ) -> tuple[list[Tensor], Tensor, Tensor]:
        """Return sampled boxes per image, their labels (0 = background) and box targets."""
        samples, labels_all, regression_all = [], [], []
        for proposal, target in zip(proposals, targets):
            gt = target["boxes"]
            candidates = torch.cat((proposal, gt))
            matched, labels = match_boxes(
                candidates, gt, foreground_iou=self.iou_threshold, background_iou=self.iou_threshold,
            )
            positive, negative = sample_boxes(
                labels, self.batch_size_per_image, self.positive_fraction,
            )
            samples.append(candidates[torch.cat((positive, negative))])
            # RoI labels reserve 0 for background; the public label contract is zero-based.
            class_ids = target["labels"][matched[positive]] + 1
            labels_all.append(torch.cat((class_ids, labels[negative])))
            regression_all.append(self.box_coder.encode(gt[matched[positive]], candidates[positive]))
        return samples, torch.cat(labels_all), torch.cat(regression_all)
