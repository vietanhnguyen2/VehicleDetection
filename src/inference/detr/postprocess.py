"""Decode DETR-family query predictions into per-image detections."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.ops.boxes import normalized_cxcywh_to_xyxy


class DETRPostProcessor:
    """Turn query logits and normalized boxes into detections in original image pixels.

    Supports classic DETR logits with a trailing no-object class (softmax) and
    Deformable/RT-DETR logits without it (sigmoid with top-k over queries x classes).
    DETR predicts a set, so no NMS is applied.
    """

    def __init__(self, num_classes: int, score_threshold: float = 0.05, max_detections: int = 100):
        """Set the number of object classes, score filter and per-image detection limit."""
        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be in [0, 1]")
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections <= 0:
            raise ValueError("max_detections must be a positive integer")
        self.num_classes = num_classes
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    @torch.no_grad()
    def __call__(
        self, logits: Tensor, boxes: Tensor, original_sizes: Sequence[tuple[int, int]],
    ) -> list[dict[str, Tensor]]:
        """Return one {boxes, scores, labels} dict per image."""
        if logits.ndim != 3 or boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError("DETR logits must be [B, Q, C(+1)] and boxes [B, Q, 4]")
        num_channels = logits.shape[-1]
        use_softmax = num_channels == self.num_classes + 1
        if not use_softmax and num_channels != self.num_classes:
            raise ValueError(
                f"DETR logits last dim {num_channels} does not match "
                f"num_classes={self.num_classes} (or +1)"
            )
        if len(original_sizes) != len(logits):
            raise ValueError("original_sizes must match the prediction batch size")

        results = []
        for index, (height, width) in enumerate(original_sizes):
            image_boxes = normalized_cxcywh_to_xyxy(boxes[index].float(), height, width)
            if use_softmax:
                probabilities = logits[index].float().softmax(dim=-1)[:, : self.num_classes]
                scores, labels = probabilities.max(dim=-1)
            else:
                flat_scores = logits[index].float().sigmoid().reshape(-1)
                scores, flat_indices = flat_scores.topk(min(self.max_detections, flat_scores.numel()))
                labels = flat_indices % self.num_classes
                image_boxes = image_boxes[flat_indices // self.num_classes]

            keep = (
                (scores >= self.score_threshold)
                & (image_boxes[:, 2] > image_boxes[:, 0])
                & (image_boxes[:, 3] > image_boxes[:, 1])
            )
            image_boxes, scores, labels = image_boxes[keep], scores[keep].clamp(0.0, 1.0), labels[keep]
            if len(scores) > self.max_detections:
                order = scores.argsort(descending=True)[: self.max_detections]
                image_boxes, scores, labels = image_boxes[order], scores[order], labels[order]
            results.append({"boxes": image_boxes, "scores": scores, "labels": labels.to(torch.int64)})
        return results
