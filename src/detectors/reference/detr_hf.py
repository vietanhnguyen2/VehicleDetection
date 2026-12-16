"""Adapter for Hugging Face DETR-family reference models (DETR, Deformable DETR, RT-DETR).

Kept as a reference baseline next to the local DETR; shares its preprocessing,
coordinate conversion and decoding. Requires `transformers` (`uv sync --group detr`).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor, nn

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput, validate_targets
from src.detectors.base import BaseDetectorAdapter
from src.detectors.local.detr_common import build_detr_preprocess, prepare_detr_batch
from src.inference.detr.postprocess import DETRPostProcessor
from src.ops.boxes import xyxy_to_normalized_cxcywh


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
        self.preprocess = build_detr_preprocess(model_config)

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
        pixel_values, pixel_mask, original_sizes = prepare_detr_batch(
            images, self.preprocess, self.device,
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
        pixel_values, pixel_mask, original_sizes = prepare_detr_batch(
            images, self.preprocess, self.device,
        )

        was_training = self.detector.training
        self.detector.eval()
        try:
            outputs = self.detector(pixel_values=pixel_values, pixel_mask=pixel_mask)
        finally:
            self.detector.train(was_training)

        processor = DETRPostProcessor(
            self.num_classes,
            score_threshold=thresh,
            max_detections=self.model_config.detections_per_img,
        )
        outputs = processor(outputs.logits, outputs.pred_boxes, original_sizes)
        return [DetectionPrediction(**output) for output in outputs]
