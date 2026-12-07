"""Connect the local FCOS model to the shared trainer and evaluator."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.collate import batch_images
from src.data.contracts import (
    DetectionPrediction,
    TargetDict,
    TrainStepOutput,
    move_targets_to_device,
    validate_images,
    validate_targets,
)
from src.data.transform import Compose, Normalize, Resize
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import register_detector
from src.inference.fcos.postprocess import FCOSPostProcessor
from src.models.fcos.fcos import FCOS
from src.training.fcos.loss import FCOSLoss
from src.training.fcos.target_assignment import TargetAssigner


@register_detector("fcos")
class FCOSDetector(BaseDetectorAdapter):
    """Train and predict using the from-scratch FCOS implementation."""

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the local network, target assigner and losses from config."""
        super().__init__(model_config)
        if model_config.variant.lower() not in {"resnet50_fpn", "default"}:
            raise ValueError("FCOS supports the resnet50_fpn variant")
        if model_config.pretrained:
            raise ValueError(
                "Local FCOS has no pretrained detector weights; set model.pretrained=false. "
                "Use model.pretrained_backbone for optional ImageNet weights."
            )
        extra = model_config.extra
        self.network = FCOS(
            num_classes=self.num_classes,
            pretrained_backbone=model_config.pretrained_backbone,
            prior_probability=float(extra.get("prior_probability", 0.01)),
        )
        self.preprocess = Compose(
            [
                Resize(model_config.min_size, model_config.max_size),
                Normalize(),
            ]
        )
        self.assigner = TargetAssigner(
            num_classes=self.num_classes,
            center_sampling_radius=float(extra.get("center_sampling_radius", 0.0)),
        )
        self.criterion = FCOSLoss(
            alpha=float(extra.get("focal_alpha", 0.25)),
            gamma=float(extra.get("focal_gamma", 2.0)),
        )

        trainable = model_config.trainable_backbone_layers
        trainable = 5 if trainable is None else trainable
        stages = ("layer4", "layer3", "layer2", "layer1", "conv1")[:trainable]
        if trainable == 5:
            stages += ("bn1",)
        self._frozen_stages = tuple(
            name
            for name in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")
            if name not in stages
        )
        for name in self._frozen_stages:
            getattr(self.network.backbone, name).requires_grad_(False)

        freeze_bn = extra.get("freeze_backbone_bn", False)
        if not isinstance(freeze_bn, bool):
            raise ValueError("model.extra.freeze_backbone_bn must be a boolean")
        self._freeze_backbone_bn = freeze_bn
        if self._freeze_backbone_bn:
            for module in self.network.backbone.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.requires_grad_(False)
        self.train(self.training)

    def train(self, mode: bool = True):
        """Set model mode while keeping frozen backbone stages and BN statistics fixed."""
        super().train(mode)
        for name in self._frozen_stages:
            getattr(self.network.backbone, name).eval()
        if self._freeze_backbone_bn:
            for module in self.network.backbone.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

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

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Compute focal, GIoU and centerness losses for the shared trainer."""
        batch, image_sizes, _, targets = self._prepare_images(images, targets)
        predictions, features = self.network(batch)
        assigned = self.assigner(features, targets, image_sizes)
        losses = self.criterion(predictions, assigned)
        return TrainStepOutput(total_loss=sum(losses.values()), losses=losses)

    @torch.no_grad()
    def predict(
        self,
        images: Sequence[Tensor],
        *,
        score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        """Return decoded detections in the input image coordinates."""
        config = self.model_config
        processor = FCOSPostProcessor(
            score_threshold=config.score_thresh if score_thresh is None else float(score_thresh),
            nms_threshold=config.nms_thresh,
            pre_nms_topk=int(config.extra.get("topk_candidates", 1000)),
            max_detections=config.detections_per_img,
            min_box_size=float(config.extra.get("min_box_size", 0.0)),
        )
        modes = {module: module.training for module in self.modules()}
        self.eval()
        try:
            batch, image_sizes, original_sizes, _ = self._prepare_images(images)
            predictions, _ = self.network(batch)
            outputs = processor(predictions, image_sizes, original_sizes)
        finally:
            for module, mode in modes.items():
                module.training = mode
        return [DetectionPrediction(**output) for output in outputs]
