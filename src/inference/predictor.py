"""Detector-agnostic single-image and video-frame sequence inference & visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from src.config.experiment import ExperimentConfig
from src.data.contracts import DetectionPrediction
from src.models.base import BaseDetectorAdapter
from src.models.registry import build_detector
from src.training.checkpointing import load_weights

_CLASS_PALETTE: tuple[str, ...] = (
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#bfef45",
)


def pil_to_tensor(image: Image.Image) -> Tensor:
    """Convert an RGB PIL image into a [3, H, W] float32 Tensor in [0.0, 1.0]."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def draw_detections(
    image: Image.Image,
    prediction: DetectionPrediction,
    class_names: Sequence[str],
) -> Image.Image:
    """Render bounding boxes, class names, and confidence scores onto a copy of `image`."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    pred_cpu = prediction.cpu()
    boxes = pred_cpu.boxes.tolist()
    scores = pred_cpu.scores.tolist()
    labels = pred_cpu.labels.tolist()

    for box, score, label in zip(boxes, scores, labels):
        if not 0 <= label < len(class_names):
            raise ValueError(f"Predicted label {label} is outside [0, {len(class_names) - 1}]")
        color = _CLASS_PALETTE[label % len(_CLASS_PALETTE)]
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        caption = f"{class_names[label]} {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), caption)
        text_h = bottom - top
        text_y = max(0.0, y1 - text_h - 4.0)
        draw.rectangle((x1, text_y, x1 + (right - left) + 6.0, text_y + text_h + 4.0), fill=color)
        draw.text((x1 + 3.0, text_y + 2.0 - top), caption, fill="white")

    return annotated


class DetectorPredictor:
    """Unified inference wrapper supporting single images and ordered video frame sequences."""

    def __init__(
        self,
        model: BaseDetectorAdapter,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self.device = torch.device(device) if device is not None else model.device
        self.model = model.to(self.device).eval()

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        weights_path: str | Path | None = None,
        device: torch.device | str | None = None,
    ) -> DetectorPredictor:
        target_device = torch.device(device or config.resolve_device())
        model = build_detector(config.model)
        if weights_path is not None:
            load_weights(model, weights_path, strict=True)
        return cls(model, device=target_device)

    @torch.inference_mode()
    def predict_image(
        self,
        image: Image.Image,
        *,
        score_thresh: float | None = None,
    ) -> tuple[Image.Image, DetectionPrediction]:
        tensor = pil_to_tensor(image).to(self.device)
        prediction = self.model.predict([tensor], score_thresh=score_thresh)[0].cpu()
        annotated = draw_detections(image, prediction, self.model.class_names)
        return annotated, prediction

    @torch.inference_mode()
    def predict_sequence(
        self,
        frames: Sequence[Image.Image],
        *,
        score_thresh: float | None = None,
        batch_size: int = 1,
    ) -> list[DetectionPrediction]:
        """Run batched detection over an ordered sequence of video frames."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        results: list[DetectionPrediction] = []
        for start in range(0, len(frames), batch_size):
            chunk = frames[start : start + batch_size]
            tensors = [pil_to_tensor(frame).to(self.device) for frame in chunk]
            preds = self.model.predict(tensors, score_thresh=score_thresh)
            results.extend(pred.cpu() for pred in preds)
        return results
