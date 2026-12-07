"""Adapters for local DETR and Hugging Face DETR-family reference models.

Handles ImageNet normalization, padded `pixel_mask` generation, canonical pixel
`xyxy` <-> normalized `cxcywh` coordinate conversion, both softmax (classic DETR)
and sigmoid focal (Deformable DETR / RT-DETR) prediction decoding, and
differential backbone learning rate via `optimizer.backbone_lr`.
"""

from __future__ import annotations

from typing import Any, Sequence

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
from src.data.transform import Normalize
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import register_detector

DC5_DETR_VARIANT = "resnet50_dc5"
LOCAL_DETR_VARIANTS = frozenset({"resnet50", DC5_DETR_VARIANT})


def xyxy_to_normalized_cxcywh(boxes: Tensor, height: int, width: int) -> Tensor:
    """Convert pixel [N, 4] xyxy boxes to normalized [0, 1] cxcywh format."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    cx = ((x1 + x2) * 0.5) / float(width)
    cy = ((y1 + y2) * 0.5) / float(height)
    bw = (x2 - x1) / float(width)
    bh = (y2 - y1) / float(height)
    return torch.stack((cx, cy, bw, bh), dim=-1).clamp(0.0, 1.0)


def normalized_cxcywh_to_xyxy(boxes: Tensor, height: int, width: int) -> Tensor:
    """Convert normalized [N, 4] cxcywh boxes back to clamped pixel xyxy boxes."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    cx, cy, bw, bh = boxes.unbind(dim=-1)
    x1 = ((cx - 0.5 * bw) * float(width)).clamp(0.0, float(width))
    y1 = ((cy - 0.5 * bh) * float(height)).clamp(0.0, float(height))
    x2 = ((cx + 0.5 * bw) * float(width)).clamp(0.0, float(width))
    y2 = ((cy + 0.5 * bh) * float(height)).clamp(0.0, float(height))
    return torch.stack((x1, y1, x2, y2), dim=-1)


def prepare_detr_inputs(
    images: Sequence[Tensor],
    *,
    device: torch.device,
    min_size: int | None = None,
    max_size: int | None = None,
    size_divisible: int = 32,
) -> tuple[Tensor, Tensor, list[tuple[int, int]]]:
    """Normalize RGB [0, 1] images, optionally resize preserving aspect, pad, and build pixel_mask."""
    image_list = validate_images(images)
    normalize = Normalize()

    original_sizes: list[tuple[int, int]] = []
    processed: list[Tensor] = []
    for image in image_list:
        h, w = int(image.shape[-2]), int(image.shape[-1])
        original_sizes.append((h, w))
        tensor = image.to(device=device, dtype=torch.float32)
        if min_size is not None and max_size is not None:
            short, long_side = min(h, w), max(h, w)
            scale = min_size / float(short)
            if round(long_side * scale) > max_size:
                scale = max_size / float(long_side)
            new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
            if (new_h, new_w) != (h, w):
                tensor = F.interpolate(
                    tensor.unsqueeze(0),
                    size=(new_h, new_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
        processed.append(normalize(tensor))

    pixel_values, resized_sizes = batch_images(processed, size_divisible=size_divisible)
    bsz, _, pad_h, pad_w = pixel_values.shape
    pixel_mask = torch.zeros((bsz, pad_h, pad_w), dtype=torch.long, device=device)
    for idx, (rh, rw) in enumerate(resized_sizes):
        pixel_mask[idx, :rh, :rw] = 1
    return pixel_values, pixel_mask, original_sizes


def decode_detr_outputs(
    logits: Tensor,
    pred_boxes: Tensor,
    original_sizes: Sequence[tuple[int, int]],
    *,
    num_classes: int,
    score_thresh: float,
    max_detections: int,
) -> list[DetectionPrediction]:
    """Decode both classic DETR (C+1 softmax) and Deformable/RT-DETR (C sigmoid) outputs."""
    if logits.ndim != 3 or pred_boxes.ndim != 3 or pred_boxes.shape[-1] != 4:
        raise ValueError("DETR logits must be [B, Q, C(+1)] and pred_boxes [B, Q, 4]")

    num_channels = logits.shape[-1]
    use_softmax = num_channels == num_classes + 1
    if not use_softmax and num_channels != num_classes:
        raise ValueError(
            f"DETR logits last dim {num_channels} does not match num_classes={num_classes} (or +1)"
        )

    predictions: list[DetectionPrediction] = []
    for idx, (h, w) in enumerate(original_sizes):
        boxes_xyxy = normalized_cxcywh_to_xyxy(pred_boxes[idx].to(torch.float32), h, w)
        if use_softmax:
            probs = torch.softmax(logits[idx].to(torch.float32), dim=-1)[:, :num_classes]
            scores, labels = probs.max(dim=-1)
        else:
            probs = torch.sigmoid(logits[idx].to(torch.float32))
            flat_scores = probs.reshape(-1)
            topk = min(max_detections, flat_scores.numel())
            top_scores, top_indices = torch.topk(flat_scores, k=topk)
            query_indices = top_indices // num_classes
            labels = (top_indices % num_classes).to(torch.int64)
            scores = top_scores
            boxes_xyxy = boxes_xyxy[query_indices]

        valid = (
            (scores >= score_thresh)
            & (boxes_xyxy[:, 2] > boxes_xyxy[:, 0])
            & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
        )
        boxes_xyxy = boxes_xyxy[valid]
        scores = scores[valid].clamp(0.0, 1.0)
        labels = labels[valid].to(torch.int64)

        if len(scores) > max_detections:
            order = scores.argsort(descending=True)[:max_detections]
            boxes_xyxy = boxes_xyxy[order]
            scores = scores[order]
            labels = labels[order]

        predictions.append(
            DetectionPrediction(boxes=boxes_xyxy, scores=scores, labels=labels)
        )
    return predictions


def _build_hf_detr(model_config: ModelConfig) -> nn.Module:
    try:
        from transformers import AutoConfig, AutoModelForObjectDetection
    except ImportError as exc:
        raise ImportError(
            "DETRAdapter requires `transformers` (and `timm`). "
            "Install with `uv sync --group train --group detr`."
        ) from exc

    id2label = {idx: name for idx, name in enumerate(model_config.class_names)}
    label2id = {name: idx for idx, name in id2label.items()}
    checkpoint = model_config.weights or model_config.variant

    if model_config.pretrained:
        return AutoModelForObjectDetection.from_pretrained(
            checkpoint,
            num_labels=model_config.num_classes,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
    hf_config = AutoConfig.from_pretrained(
        checkpoint,
        num_labels=model_config.num_classes,
        id2label=id2label,
        label2id=label2id,
    )
    return AutoModelForObjectDetection.from_config(hf_config)


class DETRAdapter(BaseDetectorAdapter):
    """End-to-end Transformer detector adapter (DETR, Deformable DETR, RT-DETR)."""

    def __init__(self, model_config: ModelConfig, *, detector: nn.Module | None = None) -> None:
        super().__init__(model_config)
        self.detector = detector if detector is not None else _build_hf_detr(model_config)

    def _build_hf_labels(
        self,
        targets: Sequence[TargetDict],
        original_sizes: Sequence[tuple[int, int]],
    ) -> list[dict[str, Tensor]]:
        hf_labels: list[dict[str, Tensor]] = []
        for target, (h, w) in zip(targets, original_sizes):
            boxes_xyxy = target["boxes"].to(device=self.device, dtype=torch.float32)
            boxes_cxcywh = xyxy_to_normalized_cxcywh(boxes_xyxy, h, w)
            class_labels = target["labels"].to(device=self.device, dtype=torch.int64)
            hf_labels.append({"class_labels": class_labels, "boxes": boxes_cxcywh})
        return hf_labels

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        target_list = validate_targets(targets, num_classes=self.num_classes)
        pixel_values, pixel_mask, original_sizes = prepare_detr_inputs(
            images,
            device=self.device,
            min_size=self.model_config.min_size,
            max_size=self.model_config.max_size,
        )
        if len(target_list) != len(original_sizes):
            raise ValueError("images and targets must have the same batch size")
        hf_labels = self._build_hf_labels(target_list, original_sizes)

        was_training = self.detector.training
        self.detector.train()
        try:
            outputs = self.detector(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                labels=hf_labels,
            )
        finally:
            self.detector.train(was_training)

        total_loss = outputs.loss.reshape(())
        raw_loss_dict: dict[str, Any] = getattr(outputs, "loss_dict", None) or {"loss_total": total_loss}
        losses = {
            str(key): (val.reshape(()) if isinstance(val, Tensor) else torch.tensor(float(val), device=self.device))
            for key, val in raw_loss_dict.items()
        }
        return TrainStepOutput(total_loss=total_loss, losses=losses)

    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        thresh = self.model_config.score_thresh if score_thresh is None else float(score_thresh)
        pixel_values, pixel_mask, original_sizes = prepare_detr_inputs(
            images,
            device=self.device,
            min_size=self.model_config.min_size,
            max_size=self.model_config.max_size,
        )

        was_training = self.detector.training
        self.detector.eval()
        try:
            outputs = self.detector(pixel_values=pixel_values, pixel_mask=pixel_mask)
        finally:
            self.detector.train(was_training)

        return decode_detr_outputs(
            outputs.logits,
            outputs.pred_boxes,
            original_sizes,
            num_classes=self.num_classes,
            score_thresh=thresh,
            max_detections=self.model_config.detections_per_img,
        )


class DETRDetector(BaseDetectorAdapter):
    """Connect the local DETR to the shared training and inference contracts."""

    def __init__(self, model_config: ModelConfig) -> None:
        from src.models.detr.detr import DETR
        from src.training.detr import DETRLoss

        super().__init__(model_config)
        if model_config.pretrained:
            raise ValueError(
                "Local DETR has no pretrained detector weights. Set model.pretrained=false "
                "and use model.pretrained_backbone for optional ImageNet initialization."
            )
        extra = model_config.extra
        trainable = model_config.trainable_backbone_layers
        self.network = DETR(
            num_classes=self.num_classes,
            pretrained_backbone=model_config.pretrained_backbone,
            trainable_backbone_layers=3 if trainable is None else trainable,
            dilate_last_stage=model_config.variant.lower() == DC5_DETR_VARIANT,
            num_queries=int(extra.get("num_queries", 100)),
            hidden_dim=int(extra.get("hidden_dim", 256)),
            num_heads=int(extra.get("num_heads", 8)),
            encoder_layers=int(extra.get("encoder_layers", 6)),
            decoder_layers=int(extra.get("decoder_layers", 6)),
            feedforward_dim=int(extra.get("feedforward_dim", 2048)),
            dropout=float(extra.get("dropout", 0.1)),
            aux_loss=bool(extra.get("aux_loss", True)),
        )
        self.criterion = DETRLoss(self.num_classes)

    def _prepare_images(self, images: Sequence[Tensor]) -> tuple[Tensor, Tensor, list[tuple[int, int]]]:
        return prepare_detr_inputs(
            images, device=self.device, min_size=self.model_config.min_size,
            max_size=self.model_config.max_size,
        )

    def compute_loss(
        self, images: Sequence[Tensor], targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        targets = validate_targets(targets, num_classes=self.num_classes)
        pixel_values, pixel_mask, sizes = self._prepare_images(images)
        if len(targets) != len(sizes):
            raise ValueError("images and targets must have the same batch size")

        normalized_targets = [
            {
                "boxes": xyxy_to_normalized_cxcywh(
                    target["boxes"].to(device=self.device, dtype=torch.float32), height, width,
                ),
                "labels": target["labels"].to(self.device),
            }
            for target, (height, width) in zip(targets, sizes)
        ]
        prediction, auxiliary = self.network(pixel_values, pixel_mask)
        return self.criterion(prediction, auxiliary, normalized_targets)

    @torch.no_grad()
    def predict(
        self, images: Sequence[Tensor], *, score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        config = self.model_config
        pixel_values, pixel_mask, sizes = self._prepare_images(images)
        was_training = self.network.training
        self.network.eval()
        try:
            prediction, _ = self.network(pixel_values, pixel_mask)
        finally:
            self.network.train(was_training)
        return decode_detr_outputs(
            prediction["logits"], prediction["boxes"], sizes,
            num_classes=self.num_classes,
            score_thresh=config.score_thresh if score_thresh is None else score_thresh,
            max_detections=config.detections_per_img,
        )


@register_detector("detr")
def build_detr(model_config: ModelConfig) -> BaseDetectorAdapter:
    if model_config.variant.lower() in LOCAL_DETR_VARIANTS:
        return DETRDetector(model_config)
    return DETRAdapter(model_config)
