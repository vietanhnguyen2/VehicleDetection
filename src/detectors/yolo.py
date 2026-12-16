"""YOLO adapter (real-time one-stage CNN family via Ultralytics YOLOv8 / YOLO11).

Provides:
  1. Pure-PyTorch letterbox & box rescaling helpers so coordinate mapping is
     consistent and unit-testable without Ultralytics installed.
  2. Unified `predict()` returning canonical `DetectionPrediction` objects so
     YOLO shares the exact same `DetectionEvaluator`, ignore-region filter, and
     latency/VRAM benchmarker as Faster R-CNN, FCOS, and DETR.
  3. Unified `compute_loss()` bridging canonical targets to Ultralytics'
     `DetectionModel.loss(batch)` for step-based training, plus `train_native()`
     to optionally run Ultralytics' built-in training recipe for comparison.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.config.model import ModelConfig
from src.data.contracts import (
    DetectionPrediction,
    TargetDict,
    TrainStepOutput,
    validate_images,
    validate_targets,
)
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import register_detector


def letterbox_images(
    images: Sequence[Tensor],
    *,
    target_size: int = 640,
    pad_value: float = 114.0 / 255.0,
) -> tuple[Tensor, list[tuple[float, float, float, int, int]]]:
    """Resize preserving aspect ratio and center-pad into [B, 3, S, S].

    Returns `(batched, meta)` where each metadata tuple is
    `(scale, pad_x, pad_y, orig_h, orig_w)`.
    """
    image_list = validate_images(images)
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    first = image_list[0]
    batched = first.new_full((len(image_list), 3, target_size, target_size), pad_value)
    meta: list[tuple[float, float, float, int, int]] = []

    for idx, image in enumerate(image_list):
        orig_h, orig_w = int(image.shape[-2]), int(image.shape[-1])
        scale = min(target_size / float(orig_h), target_size / float(orig_w))
        new_h = max(1, int(round(orig_h * scale)))
        new_w = max(1, int(round(orig_w * scale)))
        resized = F.interpolate(
            image.unsqueeze(0).to(torch.float32),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        pad_y = (target_size - new_h) // 2
        pad_x = (target_size - new_w) // 2
        batched[idx, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        meta.append((scale, float(pad_x), float(pad_y), orig_h, orig_w))
    return batched, meta


def targets_to_yolo_batch(
    batched_images: Tensor,
    targets: Sequence[TargetDict],
    letterbox_meta: Sequence[tuple[float, float, float, int, int]],
) -> dict[str, Tensor]:
    """Convert canonical pixel xyxy targets into Ultralytics normalized xywh batch dict."""
    target_size = float(batched_images.shape[-1])
    device = batched_images.device
    batch_indices: list[Tensor] = []
    cls_list: list[Tensor] = []
    bboxes_list: list[Tensor] = []

    for idx, (target, (scale, pad_x, pad_y, _orig_h, _orig_w)) in enumerate(
        zip(targets, letterbox_meta)
    ):
        boxes = target["boxes"].to(device=device, dtype=torch.float32)
        labels = target["labels"].to(device=device, dtype=torch.float32)
        if boxes.numel() == 0:
            continue
        x1 = boxes[:, 0] * scale + pad_x
        y1 = boxes[:, 1] * scale + pad_y
        x2 = boxes[:, 2] * scale + pad_x
        y2 = boxes[:, 3] * scale + pad_y
        cx = ((x1 + x2) * 0.5) / target_size
        cy = ((y1 + y2) * 0.5) / target_size
        bw = (x2 - x1) / target_size
        bh = (y2 - y1) / target_size
        xywh = torch.stack((cx, cy, bw, bh), dim=-1).clamp(0.0, 1.0)

        batch_indices.append(torch.full((len(boxes),), idx, dtype=torch.float32, device=device))
        cls_list.append(labels.unsqueeze(-1))
        bboxes_list.append(xywh)

    if batch_indices:
        batch_idx = torch.cat(batch_indices, dim=0)
        cls_tensor = torch.cat(cls_list, dim=0)
        bboxes_tensor = torch.cat(bboxes_list, dim=0)
    else:
        batch_idx = torch.zeros((0,), dtype=torch.float32, device=device)
        cls_tensor = torch.zeros((0, 1), dtype=torch.float32, device=device)
        bboxes_tensor = torch.zeros((0, 4), dtype=torch.float32, device=device)

    return {
        "img": batched_images,
        "batch_idx": batch_idx,
        "cls": cls_tensor,
        "bboxes": bboxes_tensor,
    }


def scale_boxes_from_letterbox(
    boxes: Tensor,
    *,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_h: int,
    orig_w: int,
) -> Tensor:
    """Map letterbox xyxy predictions back into original image pixel coordinates."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    unpadded = boxes.clone()
    unpadded[:, 0::2] = (unpadded[:, 0::2] - pad_x) / scale
    unpadded[:, 1::2] = (unpadded[:, 1::2] - pad_y) / scale
    unpadded[:, 0::2] = unpadded[:, 0::2].clamp(0.0, float(orig_w))
    unpadded[:, 1::2] = unpadded[:, 1::2].clamp(0.0, float(orig_h))
    return unpadded


def _load_ultralytics_yolo(model_config: ModelConfig) -> tuple[Any, nn.Module]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "YOLOAdapter requires `ultralytics`. Install with `uv sync --group train --group yolo`."
        ) from exc

    source = model_config.weights or model_config.variant
    yolo_app = YOLO(source)
    return yolo_app, yolo_app.model


@register_detector("yolo")
class YOLOAdapter(BaseDetectorAdapter):
    """Ultralytics YOLO adapter with unified evaluation/benchmarking and step/native training."""

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        yolo_app: Any = None,
        detector: nn.Module | None = None,
    ) -> None:
        super().__init__(model_config)
        if detector is not None:
            self._yolo_app = yolo_app
            self.detector = detector
        else:
            self._yolo_app, self.detector = _load_ultralytics_yolo(model_config)
        self.imgsz = int(model_config.extra.get("imgsz", model_config.max_size))

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        target_list = validate_targets(targets, num_classes=self.num_classes)
        batched, meta = letterbox_images(
            [img.to(self.device) for img in images],
            target_size=self.imgsz,
        )
        if len(target_list) != len(meta):
            raise ValueError("images and targets must have the same batch size")

        batch = targets_to_yolo_batch(batched, target_list, meta)
        if not hasattr(self.detector, "loss"):
            raise RuntimeError("Underlying YOLO detector does not expose a `.loss(batch)` method")

        was_training = self.detector.training
        self.detector.train()
        try:
            loss_result = self.detector.loss(batch)
        finally:
            self.detector.train(was_training)

        # Ultralytics DetectionModel.loss returns (loss_tensor, loss_items[3]) where
        # loss_tensor may be shape [3] or scalar depending on Ultralytics version.
        if isinstance(loss_result, tuple):
            raw_loss, loss_items = loss_result[0], loss_result[1]
            total_loss = raw_loss.sum() if raw_loss.ndim > 0 else raw_loss
            if isinstance(loss_items, Tensor) and loss_items.numel() >= 3:
                losses = {
                    "loss_box": loss_items[0].reshape(()),
                    "loss_cls": loss_items[1].reshape(()),
                    "loss_dfl": loss_items[2].reshape(()),
                }
            else:
                losses = {"loss_total": total_loss.detach()}
        elif isinstance(loss_result, dict):
            losses = {str(k): v.reshape(()) for k, v in loss_result.items()}
            total_loss = sum(losses.values())
        else:
            total_loss = loss_result.sum() if loss_result.ndim > 0 else loss_result
            losses = {"loss_total": total_loss}
        return TrainStepOutput(total_loss=total_loss.reshape(()), losses=losses)

    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        image_list = [img.to(self.device) for img in validate_images(images)]
        thresh = self.model_config.score_thresh if score_thresh is None else float(score_thresh)

        if self._yolo_app is not None and callable(self._yolo_app):
            # Convert [3, H, W] float [0, 1] RGB -> HWC uint8 numpy for Ultralytics predict API.
            import numpy as np

            np_images = [
                (img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                for img in image_list
            ]
            # Ultralytics expects BGR for numpy arrays.
            bgr_images = [arr[:, :, ::-1].copy() for arr in np_images]
            results = self._yolo_app.predict(
                bgr_images,
                imgsz=self.imgsz,
                conf=thresh,
                iou=self.model_config.nms_thresh,
                max_det=self.model_config.detections_per_img,
                device=str(self.device),
                verbose=False,
            )
            predictions: list[DetectionPrediction] = []
            for img, res in zip(image_list, results):
                h, w = int(img.shape[-2]), int(img.shape[-1])
                if res.boxes is None or len(res.boxes) == 0:
                    predictions.append(
                        DetectionPrediction(
                            boxes=torch.zeros((0, 4), dtype=torch.float32, device=self.device),
                            scores=torch.zeros((0,), dtype=torch.float32, device=self.device),
                            labels=torch.zeros((0,), dtype=torch.int64, device=self.device),
                        )
                    )
                    continue
                boxes = res.boxes.xyxy.to(device=self.device, dtype=torch.float32)
                scores = res.boxes.conf.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
                labels = res.boxes.cls.to(device=self.device, dtype=torch.int64)
                boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(w))
                boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(h))
                valid = (
                    (labels >= 0)
                    & (labels < self.num_classes)
                    & (boxes[:, 2] > boxes[:, 0])
                    & (boxes[:, 3] > boxes[:, 1])
                )
                predictions.append(
                    DetectionPrediction(boxes=boxes[valid], scores=scores[valid], labels=labels[valid])
                )
            return predictions

        # Injected pure-PyTorch mock/custom YOLO detector path for testing.
        batched, meta = letterbox_images(image_list, target_size=self.imgsz)
        was_training = self.detector.training
        self.detector.eval()
        try:
            raw_outputs = self.detector(batched)
        finally:
            self.detector.train(was_training)

        predictions = []
        for output, (scale, pad_x, pad_y, orig_h, orig_w) in zip(raw_outputs, meta):
            boxes = scale_boxes_from_letterbox(
                output["boxes"].to(torch.float32),
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                orig_h=orig_h,
                orig_w=orig_w,
            )
            scores = output["scores"].to(torch.float32).clamp(0.0, 1.0)
            labels = output["labels"].to(torch.int64)
            valid = (
                (scores >= thresh)
                & (labels >= 0)
                & (labels < self.num_classes)
                & (boxes[:, 2] > boxes[:, 0])
                & (boxes[:, 3] > boxes[:, 1])
            )
            predictions.append(
                DetectionPrediction(boxes=boxes[valid], scores=scores[valid], labels=labels[valid])
            )
        return predictions

    def train_native(self, **kwargs: Any) -> Any:
        """Optionally invoke Ultralytics' native YOLO.train(**kwargs) recipe."""
        if self._yolo_app is None:
            raise RuntimeError("Native YOLO training requires an Ultralytics YOLO application instance")
        return self._yolo_app.train(**kwargs)
