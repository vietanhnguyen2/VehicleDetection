"""Shared preprocessing for local ResNet50-FPN detectors (FCOS, RetinaNet)."""

from __future__ import annotations

import torch

from src.config.model import ModelConfig
from src.data.collate import batch_images
from src.data.contracts import move_targets_to_device, validate_images, validate_targets
from src.detectors.resnet_backbone import ResNetBackboneDetector


class ResNetFPNDetector(ResNetBackboneDetector):
    """Base for detectors whose `self.network.backbone` is the local ResNet50 with an FPN.

    Subclasses build `self.network`, then call `_configure_backbone()`.
    """

    def __init__(self, model_config: ModelConfig) -> None:
        """Validate the shared variant, then build preprocessing and pretraining checks."""
        name = type(self).display_name
        if model_config.variant.lower() not in {"resnet50_fpn", "default"}:
            raise ValueError(f"{name} supports the resnet50_fpn variant")
        super().__init__(model_config)

    def _prepare_images(self, images, targets=None):
        """Resize keeping aspect ratio, normalize canonical images and pad the batch."""
        images = validate_images(images)
        original_sizes = [tuple(image.shape[-2:]) for image in images]
        if targets is not None:
            targets = validate_targets(targets, num_classes=self.num_classes)
            if len(images) != len(targets):
                raise ValueError("images and targets must have the same batch size")
            targets = move_targets_to_device(targets, self.device)

        prepared_images = []
        prepared_targets = []
        for idx, image in enumerate(images):
            image = image.to(device=self.device, dtype=torch.float32)
            if targets is None:
                prepared_images.append(self.preprocess(image))
            else:
                resized_image, resized_target = self.preprocess(image, targets[idx])
                prepared_images.append(resized_image)
                prepared_targets.append(resized_target)

        batch, image_sizes = batch_images(prepared_images)
        return batch, image_sizes, original_sizes, prepared_targets
