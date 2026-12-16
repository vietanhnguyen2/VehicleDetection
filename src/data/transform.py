"""Shared image conversion, augmentation and normalization."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from src.data.contracts import TargetDict

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _validate_probability(p: float) -> float:
    """Check that a probability is between 0 and 1."""
    if (
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not math.isfinite(p)
        or not 0 <= p <= 1
    ):
        raise ValueError("p must be a probability between 0 and 1")
    return float(p)


def _should_apply(p: float) -> bool:
    """Choose whether to apply an augment; p=0 uses no random numbers."""
    return p == 1 or (p > 0 and torch.rand(()).item() < p)


class Compose:
    """Apply transforms in order to an image and optional target."""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image, target: TargetDict | None = None):
        for transform in self.transforms:
            if target is None:
                image = transform(image)
            else:
                image, target = transform(image, target)

        return image if target is None else (image, target)


class ToTensor:
    """Convert an RGB image to a float32 [3, H, W] tensor in [0, 1]."""

    def __call__(self, image, target: TargetDict | None = None):
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))

        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("NumPy images must be uint8 RGB arrays with shape [H, W, 3]")
            image = torch.from_numpy(image.copy()).permute(2, 0, 1)

        if (
            not isinstance(image, Tensor)
            or image.ndim != 3
            or image.shape[0] != 3
            or min(image.shape[-2:]) <= 0
        ):
            raise ValueError("Tensor images must have shape [3, H, W]")

        if image.dtype == torch.uint8:
            image = image.to(torch.float32) / 255.0
        elif image.is_floating_point():
            image = image.to(torch.float32)
        else:
            raise ValueError("Tensor images must be uint8 or floating point")

        image = image.contiguous()
        return image if target is None else (image, target)


class Resize:
    """Resize an image, boxes and ignore regions while keeping its aspect ratio."""

    def __init__(self, min_size: int, max_size: int) -> None:
        """Set the short-side target and long-side limit."""
        if any(
            isinstance(size, bool) or not isinstance(size, int) for size in (min_size, max_size)
        ):
            raise ValueError("resize sizes must be integers")
        if min_size <= 0 or max_size < min_size:
            raise ValueError("min_size must be positive and no greater than max_size")
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        """Resize tensor images and matching XYXY fields; keep raw metadata."""
        if (
            not isinstance(image, Tensor)
            or image.ndim != 3
            or image.shape[0] != 3
            or not image.is_floating_point()
            or min(image.shape[-2:]) <= 0
        ):
            raise ValueError("Resize expects a floating-point [3, H, W] tensor")
        height, width = image.shape[-2:]
        scale = min(self.min_size / min(height, width), self.max_size / max(height, width))
        new_height, new_width = max(1, int(height * scale)), max(1, int(width * scale))
        if (new_height, new_width) != (height, width):
            image = F.interpolate(
                image[None],
                size=(new_height, new_width),
                mode="bilinear",
                align_corners=False,
            )[0]

        if target is not None:
            target = dict(target)
            for key in ("boxes", "ignored_regions"):
                if key in target:
                    boxes = target[key]
                    factors = boxes.new_tensor([new_width / width, new_height / height] * 2)
                    target[key] = boxes * factors

        return image if target is None else (image, target)


class Normalize:
    """Normalize each image channel using (value - mean) / std."""

    def __init__(
        self,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)

        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each contain three values")
        if not all(math.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError("mean and std must be finite")
        if any(value <= 0 for value in self.std):
            raise ValueError("std must contain positive values")

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if (
            not isinstance(image, Tensor)
            or image.ndim != 3
            or image.shape[0] != 3
            or not image.is_floating_point()
        ):
            raise ValueError("Normalize expects a floating-point [3, H, W] tensor")

        mean = image.new_tensor(self.mean).view(3, 1, 1)
        std = image.new_tensor(self.std).view(3, 1, 1)
        image = (image - mean) / std
        return image if target is None else (image, target)


class RandomHorizontalFlip:
    """Randomly flip an image, its boxes and ignore regions horizontally."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = _validate_probability(p)

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if not _should_apply(self.p):
            return image if target is None else (image, target)

        width = image.shape[-1]
        image = image.flip(-1)

        if target is not None:
            target = dict(target)
            # Raw XML coordinates and other metadata stay unchanged.
            for key in ("boxes", "ignored_regions"):
                if key in target:
                    boxes = target[key].clone()
                    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
                    target[key] = boxes

        return image if target is None else (image, target)


class ColorJitter:
    """Randomly change brightness, contrast and saturation without moving boxes."""

    def __init__(
        self,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
        p: float = 1.0,
    ) -> None:
        from torchvision.transforms import ColorJitter as TorchvisionColorJitter

        self.p = _validate_probability(p)
        self.jitter = TorchvisionColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
        )

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if _should_apply(self.p):
            image = self.jitter(image)
        return image if target is None else (image, target)


class GaussianBlur:
    """Randomly blur an image while keeping boxes and labels unchanged."""

    def __init__(
        self,
        kernel_size: int = 3,
        sigma: tuple[float, float] = (0.1, 2.0),
        p: float = 0.5,
    ) -> None:
        from torchvision.transforms import GaussianBlur as TorchvisionGaussianBlur

        self.p = _validate_probability(p)
        if len(sigma) != 2 or not all(math.isfinite(value) and value > 0 for value in sigma):
            raise ValueError("sigma must contain two positive finite values")
        self.blur = TorchvisionGaussianBlur(kernel_size=kernel_size, sigma=sigma)

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if _should_apply(self.p):
            image = self.blur(image)
        return image if target is None else (image, target)


class RandomGrayscale:
    """Randomly make an image gray, keeping three channels and the same labels."""

    def __init__(self, p: float = 0.1) -> None:
        self.p = _validate_probability(p)

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if _should_apply(self.p):
            from torchvision.transforms.functional import rgb_to_grayscale

            # Keep channels writable for later ignore masking.
            image = rgb_to_grayscale(image, num_output_channels=3).contiguous()
        return image if target is None else (image, target)


class RandomScaleCrop:
    """Randomly scale an image and crop or gray-pad back to its original size.

    Zoom-out (< 1.0) exposes detectors to smaller vehicle scales while zoom-in (> 1.0)
    enlarges distant vehicles and improves generalization to unseen camera viewpoints.
    Output shape stays (3, H, W) so training batch memory remains stable.
    """

    _PER_BOX_TENSOR_KEYS = (
        "labels",
        "area",
        "iscrowd",
        "boxes_xywh_original",
        "track_ids",
        "truncation_ratio",
        "orientation",
        "speed",
        "trajectory_length",
        "occlusion_ratio",
    )
    _PER_BOX_LIST_KEYS = ("occlusions", "occlusion_source")

    def __init__(
        self,
        scale_range: Sequence[float] = (0.8, 1.25),
        p: float = 0.5,
        min_box_size: float = 2.0,
        min_visibility: float = 0.2,
        fill: float = 0.5,
    ) -> None:
        self.p = _validate_probability(p)
        if (
            len(scale_range) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                for v in scale_range
            )
            or scale_range[0] > scale_range[1]
        ):
            raise ValueError("scale_range must contain two positive finite numbers in order")
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.min_box_size = float(min_box_size)
        self.min_visibility = float(min_visibility)
        self.fill = float(fill)

    def __call__(self, image: Tensor, target: TargetDict | None = None):
        if not _should_apply(self.p):
            return image if target is None else (image, target)

        orig_h, orig_w = int(image.shape[-2]), int(image.shape[-1])
        low, high = self.scale_range
        scale = low + (high - low) * float(torch.rand(()).item())
        scaled_h = max(1, int(round(orig_h * scale)))
        scaled_w = max(1, int(round(orig_w * scale)))

        if (scaled_h, scaled_w) != (orig_h, orig_w):
            resized = F.interpolate(
                image[None],
                size=(scaled_h, scaled_w),
                mode="bilinear",
                align_corners=False,
            )[0]
        else:
            resized = image.clone()

        # Crop axes larger than (orig_h, orig_w) and gray-pad axes smaller than (orig_h, orig_w).
        canvas = torch.full((3, orig_h, orig_w), self.fill, dtype=resized.dtype, device=resized.device)
        if scaled_h >= orig_h:
            crop_y = int(torch.randint(0, scaled_h - orig_h + 1, ()).item())
            paste_y = 0
            copy_h = orig_h
            shift_y = -float(crop_y)
        else:
            crop_y = 0
            paste_y = int(torch.randint(0, orig_h - scaled_h + 1, ()).item())
            copy_h = scaled_h
            shift_y = float(paste_y)

        if scaled_w >= orig_w:
            crop_x = int(torch.randint(0, scaled_w - orig_w + 1, ()).item())
            paste_x = 0
            copy_w = orig_w
            shift_x = -float(crop_x)
        else:
            crop_x = 0
            paste_x = int(torch.randint(0, orig_w - scaled_w + 1, ()).item())
            copy_w = scaled_w
            shift_x = float(paste_x)

        canvas[:, paste_y : paste_y + copy_h, paste_x : paste_x + copy_w] = resized[
            :, crop_y : crop_y + copy_h, crop_x : crop_x + copy_w
        ]
        image = canvas.contiguous()

        if target is None:
            return image

        target = dict(target)
        scale_x = scaled_w / orig_w
        scale_y = scaled_h / orig_h

        if "boxes" in target:
            old_boxes = target["boxes"]
            num_old = len(old_boxes)
            if num_old > 0:
                scaled = old_boxes.clone().float()
                scaled[:, 0::2] = scaled[:, 0::2] * scale_x + shift_x
                scaled[:, 1::2] = scaled[:, 1::2] * scale_y + shift_y
                orig_areas = (
                    (scaled[:, 2] - scaled[:, 0]).clamp_min(0)
                    * (scaled[:, 3] - scaled[:, 1]).clamp_min(0)
                )
                clipped = scaled.clone()
                clipped[:, 0::2].clamp_(0.0, float(orig_w))
                clipped[:, 1::2].clamp_(0.0, float(orig_h))
                new_w = clipped[:, 2] - clipped[:, 0]
                new_h = clipped[:, 3] - clipped[:, 1]
                new_areas = new_w.clamp_min(0) * new_h.clamp_min(0)
                visibility = new_areas / orig_areas.clamp_min(1e-6)
                keep = (
                    (new_w >= self.min_box_size)
                    & (new_h >= self.min_box_size)
                    & (visibility >= self.min_visibility)
                )
                target["boxes"] = clipped[keep].to(dtype=old_boxes.dtype)
                kept_idx = keep.nonzero(as_tuple=True)[0].tolist()
                for key in self._PER_BOX_TENSOR_KEYS:
                    if key in target and isinstance(target[key], Tensor) and len(target[key]) == num_old:
                        target[key] = target[key][keep]
                if "area" in target and isinstance(target["area"], Tensor):
                    target["area"] = new_areas[keep].to(dtype=target["area"].dtype)
                for key in self._PER_BOX_LIST_KEYS:
                    if key in target and isinstance(target[key], list) and len(target[key]) == num_old:
                        target[key] = [target[key][i] for i in kept_idx]

        if "ignored_regions" in target:
            ign = target["ignored_regions"]
            if len(ign) > 0:
                ign_scaled = ign.clone().float()
                ign_scaled[:, 0::2] = (ign_scaled[:, 0::2] * scale_x + shift_x).clamp(0.0, float(orig_w))
                ign_scaled[:, 1::2] = (ign_scaled[:, 1::2] * scale_y + shift_y).clamp(0.0, float(orig_h))
                ign_keep = (ign_scaled[:, 2] > ign_scaled[:, 0]) & (ign_scaled[:, 3] > ign_scaled[:, 1])
                target["ignored_regions"] = ign_scaled[ign_keep].to(dtype=ign.dtype)

        return image, target
