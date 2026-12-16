"""Connect the local Faster R-CNN to the shared trainer, evaluator and predictor."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput
from src.detectors.base import BaseDetectorAdapter
from src.detectors.local.resnet import ResNetFPNDetector
from src.detectors.local.variants import FASTER_RCNN_SCRATCH_VARIANT, LOCAL_FASTER_RCNN_VARIANTS
from src.detectors.reference.faster_rcnn import FasterRCNNAdapter
from src.detectors.registry import register_detector
from src.inference.faster_rcnn.postprocess import FasterRCNNPostProcessor, scale_boxes_to_original
from src.inference.faster_rcnn.proposals import ProposalGenerator
from src.models.faster_rcnn.faster_rcnn import STRIDES, FasterRCNN
from src.ops.anchors import AnchorGenerator, BoxCoder
from src.training.faster_rcnn.box_sampling import RoISampler
from src.training.faster_rcnn.loss import RoIBoxLoss, RPNLoss

# One anchor size per level (P2-P6) with three aspect ratios; "small" shrinks them for small vehicles.
ANCHOR_SIZES = {
    "standard": (32, 64, 128, 256, 512),
    "small": (24, 48, 96, 192, 384),
}
ASPECT_RATIOS = (0.5, 1.0, 2.0)
RPN_BOX_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
ROI_BOX_WEIGHTS = (10.0, 10.0, 5.0, 5.0)


class FasterRCNNDetector(ResNetFPNDetector):
    """Train and predict with the from-scratch Faster R-CNN (ResNet-50 FPN P2-P6).

    Variant `resnet50_fpn_local` uses the BatchNorm backbone with optional ImageNet
    weights; `resnet50_fpn_gn_scratch` uses GroupNorm and trains the whole backbone
    from random initialization.
    """

    display_name = "Faster R-CNN"
    supported_variants = LOCAL_FASTER_RCNN_VARIANTS

    def __init__(self, model_config: ModelConfig) -> None:
        """Build the network, anchors, proposal stage, samplers and losses from config."""
        super().__init__(model_config)
        if model_config.weights:
            raise ValueError("Local Faster R-CNN has no detector checkpoint to load via model.weights")
        scratch = model_config.variant.lower() == FASTER_RCNN_SCRATCH_VARIANT
        if scratch and (
            model_config.pretrained_backbone
            or model_config.trainable_backbone_layers not in (None, 5)
        ):
            raise ValueError("The scratch variant initializes and trains the entire backbone")
        anchor_preset = model_config.extra.get("anchor_preset", "standard")
        if not isinstance(anchor_preset, str) or anchor_preset not in ANCHOR_SIZES:
            raise ValueError(f"anchor_preset must be one of {tuple(ANCHOR_SIZES)}")

        self.network = FasterRCNN(
            self.num_classes,
            num_anchors=len(ASPECT_RATIOS),
            pretrained_backbone=model_config.pretrained_backbone,
            group_norm_backbone=scratch,
        )
        self.anchor_generator = AnchorGenerator(
            sizes=tuple((size,) for size in ANCHOR_SIZES[anchor_preset]),
            aspect_ratios=ASPECT_RATIOS,
            strides=STRIDES,
        )
        rpn_coder = BoxCoder(RPN_BOX_WEIGHTS)
        self.roi_coder = BoxCoder(ROI_BOX_WEIGHTS)
        self.proposal_generator = ProposalGenerator(rpn_coder)
        self.rpn_loss = RPNLoss(rpn_coder)
        self.roi_sampler = RoISampler(self.roi_coder)
        roi_box_loss = str(model_config.extra.get("roi_box_loss", "smooth_l1"))
        default_box_weight = 2.0 if roi_box_loss != "smooth_l1" else 1.0
        self.roi_loss = RoIBoxLoss(
            box_loss=roi_box_loss,
            box_coder=self.roi_coder,
            nwd_weight=float(model_config.extra.get("nwd_weight", 0.5)),
            nwd_constant=float(model_config.extra.get("nwd_constant", 12.8)),
            box_loss_weight=float(model_config.extra.get("roi_box_loss_weight", default_box_weight)),
        )
        self._configure_backbone()

    def _rpn_levels(self, features, image_sizes):
        """Return, per image, (logits, deltas, anchors, valid) for every pyramid level.

        Anchors whose centers fall in the padding are invalid.
        """
        logits, deltas = self.network.rpn(features)
        anchors = self.anchor_generator(
            [tuple(feature.shape[-2:]) for feature in features], features[0].device,
        )
        centers = [(level[:, :2] + level[:, 2:]) / 2 for level in anchors]
        return [
            [
                (level_logits[index], level_deltas[index], level_anchors,
                 (level_centers[:, 0] < width) & (level_centers[:, 1] < height))
                for level_logits, level_deltas, level_anchors, level_centers
                in zip(logits, deltas, anchors, centers)
            ]
            for index, (height, width) in enumerate(image_sizes)
        ]

    def compute_loss(
        self, images: Sequence[Tensor], targets: Sequence[TargetDict],
    ) -> TrainStepOutput:
        """Return RPN objectness/box losses and RoI classification/box losses."""
        batch, image_sizes, _, targets = self._prepare_images(images, targets)
        features = self.network.features(batch)
        levels = self._rpn_levels(features, image_sizes)
        proposals = [
            self.proposal_generator(image_levels, size, training=True)
            for image_levels, size in zip(levels, image_sizes)
        ]
        rpn_losses = self.rpn_loss(levels, [target["boxes"] for target in targets])
        samples, labels, box_targets = self.roi_sampler(proposals, targets)
        class_logits, box_deltas = self.network.roi_head(features[:4], samples)
        roi_losses = self.roi_loss(
            class_logits, box_deltas, labels, box_targets, proposals=torch.cat(samples),
        )
        losses = {**rpn_losses, **roi_losses}
        return TrainStepOutput(total_loss=sum(losses.values()), losses=losses)

    def _proposals(self, images):
        batch, image_sizes, original_sizes, _ = self._prepare_images(images)
        features = self.network.features(batch)
        proposals = [
            self.proposal_generator(image_levels, size, training=False)
            for image_levels, size in zip(self._rpn_levels(features, image_sizes), image_sizes)
        ]
        return features, proposals, image_sizes, original_sizes

    @torch.no_grad()
    def propose(self, images: Sequence[Tensor]) -> list[Tensor]:
        """Return RPN proposals in original image coordinates (e.g. for proposal recall)."""

        def run():
            _, proposals, image_sizes, original_sizes = self._proposals(images)
            return [
                scale_boxes_to_original(boxes, resized, original)
                for boxes, resized, original in zip(proposals, image_sizes, original_sizes)
            ]

        return self._run_in_eval_mode(run)

    @torch.no_grad()
    def predict(
        self, images: Sequence[Tensor], *, score_thresh: float | None = None,
    ) -> list[DetectionPrediction]:
        """Return decoded detections in the input image coordinates."""
        config = self.model_config
        processor = FasterRCNNPostProcessor(
            self.roi_coder,
            score_threshold=config.score_thresh if score_thresh is None else float(score_thresh),
            nms_threshold=config.nms_thresh,
            max_detections=config.detections_per_img,
        )

        def run():
            features, proposals, image_sizes, original_sizes = self._proposals(images)
            class_logits, box_deltas = self.network.roi_head(features[:4], proposals)
            return processor(class_logits, box_deltas, proposals, image_sizes, original_sizes)

        outputs = self._run_in_eval_mode(run)
        return [DetectionPrediction(**output) for output in outputs]


@register_detector("faster_rcnn")
def build_faster_rcnn(model_config: ModelConfig) -> BaseDetectorAdapter:
    """Build the local Faster R-CNN for its variants; other variants use Torchvision."""
    if model_config.variant.lower() in LOCAL_FASTER_RCNN_VARIANTS:
        return FasterRCNNDetector(model_config)
    return FasterRCNNAdapter(model_config)
