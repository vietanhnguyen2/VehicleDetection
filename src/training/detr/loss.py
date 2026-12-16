"""Set-prediction loss for the final and auxiliary DETR decoder outputs."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.contracts import TargetDict, TrainStepOutput
from src.models.detr.detr import DETRPrediction
from src.ops.boxes import box_cxcywh_to_xyxy
from src.ops.losses import giou_loss_xyxy
from src.training.detr.matcher import HungarianMatcher


class DETRLoss(nn.Module):
    """Combine class cross-entropy, L1 and GIoU losses after Hungarian matching.

    The no-object class uses weight `no_object_weight`; box losses are summed over
    matched pairs and divided by the number of targets in the batch.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        matcher: HungarianMatcher | None = None,
        no_object_weight: float = 0.1,
        l1_weight: float = 5.0,
        giou_weight: float = 2.0,
    ) -> None:
        """Set the matcher, no-object class weight and box loss weights."""
        super().__init__()
        self.no_object = num_classes
        self.matcher = matcher if matcher is not None else HungarianMatcher()
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        class_weights = torch.ones(num_classes + 1)
        class_weights[-1] = no_object_weight
        self.register_buffer("class_weights", class_weights, persistent=False)

    def _layer_loss(
        self, prediction: DETRPrediction, targets: Sequence[TargetDict], normalizer: int,
    ) -> dict[str, Tensor]:
        logits = prediction["logits"].float()
        boxes = prediction["boxes"].float()
        classes = torch.full(logits.shape[:2], self.no_object, dtype=torch.long, device=logits.device)
        matched_boxes = []
        matched_targets = []
        for index, target in enumerate(targets):
            query_indices, target_indices = self.matcher(logits[index], boxes[index], target)
            classes[index, query_indices] = target["labels"][target_indices]
            matched_boxes.append(boxes[index, query_indices])
            matched_targets.append(target["boxes"][target_indices])

        predicted = torch.cat(matched_boxes)
        expected = torch.cat(matched_targets)
        giou = giou_loss_xyxy(box_cxcywh_to_xyxy(predicted), box_cxcywh_to_xyxy(expected))
        return {
            "classification": F.cross_entropy(logits.transpose(1, 2), classes, self.class_weights),
            "box_l1": self.l1_weight * F.l1_loss(predicted, expected, reduction="sum") / normalizer,
            "box_giou": self.giou_weight * giou.sum() / normalizer,
        }

    def forward(
        self, prediction: DETRPrediction, auxiliary: Sequence[DETRPrediction],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Return the total loss and every named loss term, including auxiliary layers."""
        normalizer = max(sum(len(target["labels"]) for target in targets), 1)
        losses = self._layer_loss(prediction, targets, normalizer)
        for index, layer_prediction in enumerate(auxiliary):
            auxiliary_losses = self._layer_loss(layer_prediction, targets, normalizer)
            losses.update({f"{name}_aux_{index}": value for name, value in auxiliary_losses.items()})
        return TrainStepOutput(total_loss=sum(losses.values()), losses=losses)
