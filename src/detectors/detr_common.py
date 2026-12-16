"""Variant names and input preparation shared by the local DETR and the Hugging Face adapter.

Kept free of model, training and inference imports so the predictor can read the
variant names without importing the detectors.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.collate import batch_images_with_mask
from src.data.contracts import validate_images
from src.data.transform import Compose, Normalize, Resize

DC5_DETR_VARIANT = "resnet50_dc5"
LOCAL_DETR_VARIANTS = frozenset({"resnet50", DC5_DETR_VARIANT})


def build_detr_preprocess(model_config: ModelConfig) -> Compose:
    """Resize keeping aspect ratio within min/max size, then apply ImageNet normalization."""
    return Compose([Resize(model_config.min_size, model_config.max_size), Normalize()])


def prepare_detr_batch(
    images: Sequence[Tensor], preprocess: Compose, device: torch.device,
) -> tuple[Tensor, Tensor, list[tuple[int, int]]]:
    """Return padded normalized images, their pixel mask and the original (H, W) sizes."""
    images = validate_images(images)
    original_sizes = [(int(image.shape[-2]), int(image.shape[-1])) for image in images]
    prepared = [preprocess(image.to(device=device, dtype=torch.float32)) for image in images]
    pixel_values, pixel_mask, _ = batch_images_with_mask(prepared)
    return pixel_values, pixel_mask, original_sizes
