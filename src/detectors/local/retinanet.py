"""Connect the local RetinaNet model to the shared trainer and evaluator."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput
from src.detectors.local.resnet import ResNetFPNDetector
from src.detectors.registry import register_detector
from src.inference.retinanet.postprocess import RetinaNetPostProcessor
from src.models.retinanet.retinanet import RetinaNet
from src.ops.anchors import AnchorGenerator, BoxCoder, octave_anchor_sizes
from src.training.retinanet.anchor_matching import AnchorMatcher
from src.training.retinanet.loss import LEVEL_NAMES, RetinaNetLoss


@register_detector("retinanet")
class RetinaNetDetector(ResNetFPNDetector):
    """Train and predict using the from-scratch RetinaNet implementation."""

    display_name = "RetinaNet"

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the network, anchors, matcher and losses from config."""
        super().__init__(model_config)
        extra = model_config.extra
        self.anchor_generator = AnchorGenerator(
            sizes=octave_anchor_sizes(
                tuple(extra.get("anchor_base_sizes", (32, 64, 128, 256, 512))),
                int(extra.get("anchor_scales_per_octave", 3)),
            ),
            aspect_ratios=tuple(extra.get("anchor_aspect_ratios", (0.5, 1.0, 2.0))),
        )
        self.box_coder = BoxCoder(
            weights=tuple(extra.get("box_coder_weights", (1.0, 1.0, 1.0, 1.0))),
        )
        self.network = RetinaNet(
            num_classes=self.num_classes,
            num_anchors=self.anchor_generator.num_anchors_per_location,
            pretrained_backbone=model_config.pretrained_backbone,
            prior_probability=float(extra.get("prior_probability", 0.01)),
        )
        self.matcher = AnchorMatcher(
            num_classes=self.num_classes,
            box_coder=self.box_coder,
            high_threshold=float(extra.get("fg_iou_thresh", 0.5)),
            low_threshold=float(extra.get("bg_iou_thresh", 0.4)),
            allow_low_quality_matches=bool(extra.get("allow_low_quality_matches", True)),
        )
        self.criterion = RetinaNetLoss(
            num_classes=self.num_classes,
            box_coder=self.box_coder,
            alpha=float(extra.get("focal_alpha", 0.25)),
            gamma=float(extra.get("focal_gamma", 2.0)),
            box_loss=str(extra.get("box_loss", "smooth_l1")),
            smooth_l1_beta=float(extra.get("smooth_l1_beta", 1.0 / 9)),
        )
        self._configure_backbone()

    def _anchors(self, features):
        """Return per-level anchors for the padded batch's P3-P7 feature maps."""
        shapes = [tuple(features[name].shape[-2:]) for name in LEVEL_NAMES]
        return self.anchor_generator(shapes, device=features["p3"].device)

    def compute_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Compute focal classification and box regression losses for the shared trainer."""
        batch, _, _, targets = self._prepare_images(images, targets)
        predictions, features = self.network(batch)
        anchors = torch.cat(self._anchors(features))
        assigned = self.matcher(anchors, targets)
        losses = self.criterion(predictions, assigned, anchors)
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
        processor = RetinaNetPostProcessor(
            box_coder=self.box_coder,
            score_threshold=config.score_thresh if score_thresh is None else float(score_thresh),
            nms_threshold=config.nms_thresh,
            pre_nms_topk=int(config.extra.get("topk_candidates", 1000)),
            max_detections=config.detections_per_img,
            min_box_size=float(config.extra.get("min_box_size", 0.0)),
        )

        def run():
            batch, image_sizes, original_sizes, _ = self._prepare_images(images)
            predictions, features = self.network(batch)
            return processor(predictions, self._anchors(features), image_sizes, original_sizes)

        outputs = self._run_in_eval_mode(run)
        return [DetectionPrediction(**output) for output in outputs]
