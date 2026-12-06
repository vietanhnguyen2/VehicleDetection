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
