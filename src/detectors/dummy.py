"""Lightweight pure-PyTorch detector adapter for fast smoke tests and CI.

Requires zero external weights or packages while exercising real Conv2d forward
passes, autograd, gradient clipping, AMP, checkpointing, evaluation, and
benchmarking through the exact same BaseDetectorAdapter contract.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.config.model import ModelConfig
from src.data.collate import batch_images
from src.data.contracts import (
    DetectionPrediction,
    TargetDict,
    TrainStepOutput,
    validate_images,
    validate_targets,
)
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import register_detector


@register_detector("dummy")
class DummyDetectorAdapter(BaseDetectorAdapter):
    """Tiny learnable query-based CNN detector used for zero-download pipeline tests."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        hidden_dim = int(model_config.extra.get("hidden_dim", 32))
        num_queries = int(model_config.extra.get("num_queries", 8))
        if hidden_dim <= 0 or num_queries <= 0:
            raise ValueError("dummy hidden_dim and num_queries must be positive")
        self.num_queries = num_queries
        self.backbone = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.box_head = nn.Linear(hidden_dim, num_queries * 4)
        self.cls_head = nn.Linear(hidden_dim, num_queries * self.num_classes)
        self.obj_head = nn.Linear(hidden_dim, num_queries)

    def _forward_raw(self, images: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor, list[tuple[int, int]]]:
        image_list = validate_images(images)
        batched, image_sizes = batch_images(image_list, size_divisible=4)
        features = self.backbone(batched).flatten(1)
        bsz = features.shape[0]
        raw_boxes = torch.sigmoid(self.box_head(features)).view(bsz, self.num_queries, 4)
        cls_logits = self.cls_head(features).view(bsz, self.num_queries, self.num_classes)
        obj_logits = self.obj_head(features).view(bsz, self.num_queries)
        return raw_boxes, cls_logits, obj_logits, image_sizes

    @staticmethod
    def _decode_cxcywh_to_xyxy(raw_boxes: Tensor, height: int, width: int) -> Tensor:
        cx = raw_boxes[:, 0] * width
        cy = raw_boxes[:, 1] * height
        bw = (raw_boxes[:, 2].clamp(min=0.05) * width).clamp(min=2.0)
        bh = (raw_boxes[:, 3].clamp(min=0.05) * height).clamp(min=2.0)
        x1 = (cx - 0.5 * bw).clamp(0.0, float(width - 1))
        y1 = (cy - 0.5 * bh).clamp(0.0, float(height - 1))
        x2 = (cx + 0.5 * bw).clamp(min=0.0, max=float(width))
        y2 = (cy + 0.5 * bh).clamp(min=0.0, max=float(height))
        x2 = torch.maximum(x2, x1 + 1.0).clamp(max=float(width))
        y2 = torch.maximum(y2, y1 + 1.0).clamp(max=float(height))
        return torch.stack((x1, y1, x2, y2), dim=-1)

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        target_list = validate_targets(targets, num_classes=self.num_classes)
        raw_boxes, cls_logits, obj_logits, image_sizes = self._forward_raw(images)
        if len(target_list) != len(image_sizes):
            raise ValueError("images and targets must have the same batch size")

        device = raw_boxes.device
        loss_box_terms: list[Tensor] = []
        loss_cls_terms: list[Tensor] = []
        loss_obj_terms: list[Tensor] = []

        for idx, (target, (h, w)) in enumerate(zip(target_list, image_sizes)):
            gt_boxes = target["boxes"].to(device=device, dtype=raw_boxes.dtype)
            gt_labels = target["labels"].to(device=device, dtype=torch.long)
            obj_target = torch.zeros(self.num_queries, device=device, dtype=obj_logits.dtype)
            num_match = min(len(gt_boxes), self.num_queries)
            if num_match > 0:
                obj_target[:num_match] = 1.0
                norm_gt = torch.stack(
                    (
                        ((gt_boxes[:num_match, 0] + gt_boxes[:num_match, 2]) * 0.5) / max(w, 1),
                        ((gt_boxes[:num_match, 1] + gt_boxes[:num_match, 3]) * 0.5) / max(h, 1),
                        (gt_boxes[:num_match, 2] - gt_boxes[:num_match, 0]) / max(w, 1),
                        (gt_boxes[:num_match, 3] - gt_boxes[:num_match, 1]) / max(h, 1),
                    ),
                    dim=-1,
                ).clamp(0.0, 1.0)
                loss_box_terms.append(F.smooth_l1_loss(raw_boxes[idx, :num_match], norm_gt))
                loss_cls_terms.append(F.cross_entropy(cls_logits[idx, :num_match], gt_labels[:num_match]))
            else:
                loss_box_terms.append(raw_boxes[idx].sum() * 0.0)
                loss_cls_terms.append(cls_logits[idx].sum() * 0.0)
            loss_obj_terms.append(F.binary_cross_entropy_with_logits(obj_logits[idx], obj_target))

        loss_box = torch.stack(loss_box_terms).mean()
        loss_cls = torch.stack(loss_cls_terms).mean()
        loss_obj = torch.stack(loss_obj_terms).mean()
        total_loss = loss_box + loss_cls + loss_obj
        return TrainStepOutput(
            total_loss=total_loss,
            losses={
                "loss_box": loss_box,
                "loss_cls": loss_cls,
                "loss_obj": loss_obj,
            },
        )

    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        thresh = self.model_config.score_thresh if score_thresh is None else float(score_thresh)
        raw_boxes, cls_logits, obj_logits, image_sizes = self._forward_raw(images)
        cls_probs = torch.softmax(cls_logits, dim=-1)
        obj_probs = torch.sigmoid(obj_logits)

        predictions: list[DetectionPrediction] = []
        for idx, (h, w) in enumerate(image_sizes):
            boxes = self._decode_cxcywh_to_xyxy(raw_boxes[idx], h, w)
            max_cls_prob, labels = cls_probs[idx].max(dim=-1)
            scores = (max_cls_prob * obj_probs[idx]).clamp(0.0, 1.0)

            keep = scores >= thresh
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            if len(scores) > self.model_config.detections_per_img:
                order = scores.argsort(descending=True)[: self.model_config.detections_per_img]
                boxes = boxes[order]
                scores = scores[order]
                labels = labels[order]

            predictions.append(
                DetectionPrediction(
                    boxes=boxes.to(torch.float32),
                    scores=scores.to(torch.float32),
                    labels=labels.to(torch.int64),
                )
            )
        return predictions
