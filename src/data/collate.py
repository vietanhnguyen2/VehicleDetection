"""Collation and padding helpers for variable-size image detection batches."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor


def detection_collate(
    batch: Sequence[tuple[Tensor, dict[str, Any]]],
) -> tuple[list[Tensor], list[dict[str, Any]]]:
    """Collate `(image, target)` pairs into parallel lists without forcing resize."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def batch_images(
    images: Sequence[Tensor],
    *,
    size_divisible: int = 32,
) -> tuple[Tensor, list[tuple[int, int]]]:
    """Pad [3, H, W] tensors into a rectangular [B, 3, H_pad, W_pad] batch.

    Images stay anchored at top-left (0, 0) with zero-padding on bottom/right so
    bounding box coordinates remain unchanged. Returns `(batched, image_sizes)`.
    """
    if not images:
        raise ValueError("images must contain at least one image")
    if isinstance(size_divisible, bool) or not isinstance(size_divisible, int) or size_divisible <= 0:
        raise ValueError("size_divisible must be a positive integer")
    first = images[0]
    for image in images:
        if (
            not isinstance(image, Tensor)
            or image.ndim != 3
            or image.shape[0] != 3
            or min(image.shape[-2:]) <= 0
        ):
            raise ValueError("each image must have shape [3, H, W] with positive H and W")
        if image.dtype != first.dtype or image.device != first.device:
            raise ValueError("all images must share dtype and device")

    image_sizes = [(int(img.shape[-2]), int(img.shape[-1])) for img in images]
    max_h = max(h for h, _ in image_sizes)
    max_w = max(w for _, w in image_sizes)
    pad_h = ((max_h + size_divisible - 1) // size_divisible) * size_divisible
    pad_w = ((max_w + size_divisible - 1) // size_divisible) * size_divisible

    batched = first.new_zeros((len(images), 3, pad_h, pad_w))
    for idx, (image, (h, w)) in enumerate(zip(images, image_sizes)):
        batched[idx, :, :h, :w] = image
    return batched, image_sizes


def batch_images_with_mask(
    images: Sequence[Tensor],
    *,
    size_divisible: int = 32,
) -> tuple[Tensor, Tensor, list[tuple[int, int]]]:
    """Pad images like `batch_images` and mark real pixels with 1 in a [B, H_pad, W_pad] mask.

    Transformer detectors such as DETR use the mask to ignore padded positions.
    """
    batched, image_sizes = batch_images(images, size_divisible=size_divisible)
    batch_size, _, pad_h, pad_w = batched.shape
    pixel_mask = torch.zeros((batch_size, pad_h, pad_w), dtype=torch.long, device=batched.device)
    for idx, (h, w) in enumerate(image_sizes):
        pixel_mask[idx, :h, :w] = 1
    return batched, pixel_mask, image_sizes
