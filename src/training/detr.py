"""Bipartite matching and set losses for the original DETR."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.contracts import TargetDict, TrainStepOutput
from src.models.detr.detr import DETRPrediction


def center_to_corners(boxes: Tensor) -> Tensor:
    """Convert normalized center-size boxes to corners without clipping."""
    center, half_size = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat((center - half_size, center + half_size), dim=-1)


@torch.no_grad()
def match_predictions(
    logits: Tensor, boxes: Tensor, target: TargetDict,
) -> tuple[Tensor, Tensor]:
    """Assign a distinct query to each target when enough queries are available."""
    from scipy.optimize import linear_sum_assignment
    from torchvision.ops import generalized_box_iou

    labels, target_boxes = target["labels"], target["boxes"]
    if labels.numel() == 0:
        empty = labels.new_empty((0,))
        return empty, empty

    class_cost = -logits.softmax(dim=-1)[:, labels]
    box_cost = torch.cdist(boxes, target_boxes, p=1)
    giou = generalized_box_iou(center_to_corners(boxes), center_to_corners(target_boxes))
    cost = class_cost + 5 * box_cost - 2 * giou
    query_indices, target_indices = linear_sum_assignment(cost.cpu().numpy())
    return (
        torch.as_tensor(query_indices, device=labels.device),
        torch.as_tensor(target_indices, device=labels.device),
    )


class DETRLoss(nn.Module):
    """Combine class CE, L1 and generalized IoU for final and auxiliary heads."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.no_object = num_classes
        class_weights = torch.ones(num_classes + 1)
        class_weights[-1] = 0.1
        self.register_buffer("class_weights", class_weights, persistent=False)

    def _layer_loss(
        self, prediction: DETRPrediction, targets: Sequence[TargetDict], normalizer: int,
    ) -> dict[str, Tensor]:
        from torchvision.ops import generalized_box_iou_loss

        logits = prediction["logits"].float()
        boxes = prediction["boxes"].float()
        classes = torch.full(logits.shape[:2], self.no_object, dtype=torch.long, device=logits.device)
        matched_boxes = []
        matched_targets = []
        for index, target in enumerate(targets):
            query_indices, target_indices = match_predictions(logits[index], boxes[index], target)
            classes[index, query_indices] = target["labels"][target_indices]
            matched_boxes.append(boxes[index, query_indices])
            matched_targets.append(target["boxes"][target_indices])

        predicted = torch.cat(matched_boxes)
        expected = torch.cat(matched_targets)
        return {
            "classification": F.cross_entropy(logits.transpose(1, 2), classes, self.class_weights),
            "box_l1": 5 * F.l1_loss(predicted, expected, reduction="sum") / normalizer,
            "box_giou": 2 * generalized_box_iou_loss(
                center_to_corners(predicted), center_to_corners(expected), reduction="sum",
            ) / normalizer,
        }

    def forward(
        self, prediction: DETRPrediction, auxiliary: Sequence[DETRPrediction],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        normalizer = max(sum(len(target["labels"]) for target in targets), 1)
        losses = self._layer_loss(prediction, targets, normalizer)
        for index, layer_prediction in enumerate(auxiliary):
            auxiliary_losses = self._layer_loss(layer_prediction, targets, normalizer)
            losses.update({f"{name}_aux_{index}": value for name, value in auxiliary_losses.items()})
        return TrainStepOutput(total_loss=sum(losses.values()), losses=losses)
