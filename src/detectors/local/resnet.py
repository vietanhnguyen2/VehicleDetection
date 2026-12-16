"""Bases for local detectors built on the ResNet50 backbone: freezing, preprocessing, batching."""

from __future__ import annotations

import torch
from torch import nn

from src.config.model import ModelConfig
from src.data.collate import batch_images
from src.data.contracts import move_targets_to_device, validate_images, validate_targets
from src.data.transform import Compose, Normalize, Resize
from src.detectors.base import BaseDetectorAdapter

RESNET_STAGES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")


class ResNetBackboneDetector(BaseDetectorAdapter):
    """Base for local detectors whose `self.network.backbone` is the local ResNet50.

    Subclasses build `self.network`, then call `_configure_backbone()`. Class attributes
    set the defaults used when the config leaves the backbone options unset.
    """

    display_name = "detector"
    default_trainable_backbone_layers = 5
    default_freeze_backbone_bn = False

    def __init__(self, model_config: ModelConfig) -> None:
        """Reject detector-level pretraining and build aspect-preserving preprocessing."""
        super().__init__(model_config)
        name = type(self).display_name
        if model_config.pretrained:
            raise ValueError(
                f"Local {name} has no pretrained detector weights; set model.pretrained=false. "
                "Use model.pretrained_backbone for optional ImageNet weights."
            )
        self.preprocess = Compose(
            [
                Resize(model_config.min_size, model_config.max_size),
                Normalize(),
            ]
        )
        self._frozen_stages: tuple[str, ...] = ()
        self._freeze_backbone_bn = False

    @property
    def _backbone(self) -> nn.Module:
        return self.network.backbone

    def _configure_backbone(self) -> None:
        """Freeze early ResNet stages and, optionally, every backbone BatchNorm."""
        trainable = self.model_config.trainable_backbone_layers
        trainable = self.default_trainable_backbone_layers if trainable is None else trainable
        stages = ("layer4", "layer3", "layer2", "layer1", "conv1")[:trainable]
        if trainable == 5:
            stages += ("bn1",)
        self._frozen_stages = tuple(name for name in RESNET_STAGES if name not in stages)
        for name in self._frozen_stages:
            getattr(self._backbone, name).requires_grad_(False)

        freeze_bn = self.model_config.extra.get(
            "freeze_backbone_bn", self.default_freeze_backbone_bn
        )
        if not isinstance(freeze_bn, bool):
            raise ValueError("model.extra.freeze_backbone_bn must be a boolean")
        self._freeze_backbone_bn = freeze_bn
        if self._freeze_backbone_bn:
            for module in self._backbone.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.requires_grad_(False)
        self.train(self.training)

    def train(self, mode: bool = True):
        """Set model mode while keeping frozen backbone stages and BN statistics fixed."""
        super().train(mode)
        for name in self._frozen_stages:
            getattr(self._backbone, name).eval()
        if self._freeze_backbone_bn:
            for module in self._backbone.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def _run_in_eval_mode(self, fn):
        """Call fn() in eval mode, then restore every submodule's previous mode."""
        modes = {module: module.training for module in self.modules()}
        self.eval()
        try:
            return fn()
        finally:
            for module, mode in modes.items():
                module.training = mode


class ResNetFPNDetector(ResNetBackboneDetector):
    """Base for detectors whose `self.network.backbone` is the local ResNet50 with an FPN.

    Subclasses build `self.network`, then call `_configure_backbone()`.
    """

    supported_variants = frozenset({"resnet50_fpn", "default"})

    def __init__(self, model_config: ModelConfig) -> None:
        """Validate the variant, then build preprocessing and pretraining checks."""
        name = type(self).display_name
        if model_config.variant.lower() not in self.supported_variants:
            raise ValueError(f"{name} supports variants {sorted(self.supported_variants)}")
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
