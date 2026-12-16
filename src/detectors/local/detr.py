"""Connect the local DETR to the shared trainer, evaluator and predictor."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput, validate_targets
from src.detectors.base import BaseDetectorAdapter
from src.detectors.local.detr_common import prepare_detr_batch
from src.detectors.local.resnet import ResNetBackboneDetector
from src.detectors.local.variants import DC5_DETR_VARIANT, LOCAL_DETR_VARIANTS
from src.detectors.reference.detr_hf import DETRAdapter
from src.detectors.registry import register_detector
from src.inference.detr.postprocess import DETRPostProcessor
from src.models.detr.detr import DETR
from src.ops.boxes import xyxy_to_normalized_cxcywh
from src.training.detr.loss import DETRLoss
from src.training.detr.matcher import HungarianMatcher

__all__ = ["DC5_DETR_VARIANT", "LOCAL_DETR_VARIANTS", "DETRDetector", "build_detr"]


class DETRDetector(ResNetBackboneDetector):
    """Train and predict using the from-scratch DETR (ResNet-50 or ResNet-50-DC5).

    Following the paper, backbone BatchNorm stays frozen and the first two
    ResNet stages are frozen unless the config says otherwise.
    """

    display_name = "DETR"
    default_trainable_backbone_layers = 3
    default_freeze_backbone_bn = True

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the local network, Hungarian matcher and set-prediction loss from config."""
        if model_config.variant.lower() not in LOCAL_DETR_VARIANTS:
            raise ValueError(f"Local DETR supports variants {sorted(LOCAL_DETR_VARIANTS)}")
        super().__init__(model_config)
        extra = model_config.extra
        self.network = DETR(
            num_classes=self.num_classes,
            pretrained_backbone=model_config.pretrained_backbone,
            dilate_last_stage=model_config.variant.lower() == DC5_DETR_VARIANT,
            num_queries=int(extra.get("num_queries", 100)),
            hidden_dim=int(extra.get("hidden_dim", 256)),
            num_heads=int(extra.get("num_heads", 8)),
            encoder_layers=int(extra.get("encoder_layers", 6)),
            decoder_layers=int(extra.get("decoder_layers", 6)),
            feedforward_dim=int(extra.get("feedforward_dim", 2048)),
            dropout=float(extra.get("dropout", 0.1)),
            aux_loss=bool(extra.get("aux_loss", True)),
        )
        self.criterion = DETRLoss(
            self.num_classes,
            matcher=HungarianMatcher(
                class_weight=float(extra.get("matcher_class_weight", 1.0)),
                l1_weight=float(extra.get("matcher_l1_weight", 5.0)),
                giou_weight=float(extra.get("matcher_giou_weight", 2.0)),
            ),
            no_object_weight=float(extra.get("no_object_weight", 0.1)),
            l1_weight=float(extra.get("l1_loss_weight", 5.0)),
            giou_weight=float(extra.get("giou_loss_weight", 2.0)),
        )
        self._configure_backbone()

    def compute_loss(
        self, images: Sequence[Tensor], targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Match queries to targets and return class, L1 and GIoU losses for every decoder layer."""
        targets = validate_targets(targets, num_classes=self.num_classes)
        pixel_values, pixel_mask, sizes = prepare_detr_batch(images, self.preprocess, self.device)
        if len(targets) != len(sizes):
            raise ValueError("images and targets must have the same batch size")

        # Boxes normalized by the original size equal boxes normalized by the resized size.
        normalized_targets = [
            {
                "boxes": xyxy_to_normalized_cxcywh(
                    target["boxes"].to(device=self.device, dtype=torch.float32), height, width,
                ),
                "labels": target["labels"].to(self.device),
            }
            for target, (height, width) in zip(targets, sizes)
        ]
        prediction, auxiliary = self.network(pixel_values, pixel_mask)
        return self.criterion(prediction, auxiliary, normalized_targets)

    @torch.no_grad()
    def predict(
        self, images: Sequence[Tensor], *, score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        """Return decoded detections in the input image coordinates."""
        config = self.model_config
        processor = DETRPostProcessor(
            self.num_classes,
            score_threshold=config.score_thresh if score_thresh is None else float(score_thresh),
            max_detections=config.detections_per_img,
        )

        def run():
            pixel_values, pixel_mask, sizes = prepare_detr_batch(
                images, self.preprocess, self.device,
            )
            prediction, _ = self.network(pixel_values, pixel_mask)
            return processor(prediction["logits"], prediction["boxes"], sizes)

        outputs = self._run_in_eval_mode(run)
        return [DetectionPrediction(**output) for output in outputs]


@register_detector("detr")
def build_detr(model_config: ModelConfig) -> BaseDetectorAdapter:
    """Build the local DETR for its variants; other variants load a Hugging Face checkpoint."""
    if model_config.variant.lower() in LOCAL_DETR_VARIANTS:
        return DETRDetector(model_config)
    return DETRAdapter(model_config)
