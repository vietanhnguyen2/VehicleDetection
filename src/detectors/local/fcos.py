"""Connect the local FCOS model to the shared trainer and evaluator."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput
from src.detectors.local.resnet import ResNetFPNDetector
from src.detectors.registry import register_detector
from src.inference.fcos.postprocess import FCOSPostProcessor
from src.models.fcos.fcos import FCOS
from src.training.fcos.loss import FCOSLoss
from src.training.fcos.target_assignment import TargetAssigner

P2_LEVEL_NAMES = ("p2", "p3", "p4", "p5", "p6")
P2_STRIDES = (4, 8, 16, 32, 64)
P2_REGRESSION_RANGES = (
    (0, 32),
    (32, 64),
    (64, 128),
    (128, 256),
    (256, float("inf")),
)


@register_detector("fcos")
class FCOSDetector(ResNetFPNDetector):
    """Train and predict using the from-scratch FCOS implementation."""

    display_name = "FCOS"

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the local network, target assigner and losses from config."""
        super().__init__(model_config)
        extra = model_config.extra
        self.use_p2 = bool(extra.get("use_p2", False))
        self.level_names = P2_LEVEL_NAMES if self.use_p2 else ("p3", "p4", "p5", "p6", "p7")
        self.strides = P2_STRIDES if self.use_p2 else (8, 16, 32, 64, 128)
        regression_ranges = (
            P2_REGRESSION_RANGES
            if self.use_p2
            else ((0, 64), (64, 128), (128, 256), (256, 512), (512, float("inf")))
        )
        self.network = FCOS(
            num_classes=self.num_classes,
            pretrained_backbone=model_config.pretrained_backbone,
            prior_probability=float(extra.get("prior_probability", 0.01)),
            use_p2=self.use_p2,
        )
        self.assigner = TargetAssigner(
            num_classes=self.num_classes,
            center_sampling_radius=float(extra.get("center_sampling_radius", 0.0)),
            level_names=self.level_names,
            strides=self.strides,
            regression_ranges=regression_ranges,
        )
        self.criterion = FCOSLoss(
            alpha=float(extra.get("focal_alpha", 0.25)),
            gamma=float(extra.get("focal_gamma", 2.0)),
            level_names=self.level_names,
        )
        self._configure_backbone()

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
            level_names=self.level_names,
            strides=self.strides,
        )

        def run():
            batch, image_sizes, original_sizes, _ = self._prepare_images(images)
            predictions, _ = self.network(batch)
            return processor(predictions, image_sizes, original_sizes)

        outputs = self._run_in_eval_mode(run)
        return [DetectionPrediction(**output) for output in outputs]
