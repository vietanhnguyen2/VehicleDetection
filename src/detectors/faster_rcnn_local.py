"""Connect the self-implemented Faster R-CNN to the detector registry."""

from typing import Sequence

import torch
from torch import Tensor

from src.config.model import ModelConfig
from src.data.contracts import DetectionPrediction, TargetDict, TrainStepOutput
from src.detectors.resnet_fpn import ResNetFPNDetector
from src.models.faster_rcnn.geometry import ANCHOR_SIZES
from src.models.faster_rcnn.network import FasterRCNN

LOCAL_FASTER_RCNN_VARIANT = "resnet50_fpn_local"


class LocalFasterRCNNAdapter(ResNetFPNDetector):
    """Connect the local Faster R-CNN to training and prediction."""

    display_name = "Faster R-CNN"
    supported_variants = (LOCAL_FASTER_RCNN_VARIANT,)

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        if model_config.weights:
            raise ValueError("Pass local Faster R-CNN checkpoints through --weights or --resume")
        anchor_preset = model_config.extra.get("anchor_preset", "standard")
        if not isinstance(anchor_preset, str) or anchor_preset not in ANCHOR_SIZES:
            raise ValueError(f"anchor_preset must be one of {tuple(ANCHOR_SIZES)}")
        self.network = FasterRCNN(
            self.num_classes,
            ANCHOR_SIZES[anchor_preset],
            pretrained_backbone=model_config.pretrained_backbone,
        )
        self._configure_backbone()

    def _prepare(self, images, targets=None):
        batch, image_sizes, original_sizes, resized_targets = self._prepare_images(images, targets)
        return self.network.features(batch), image_sizes, original_sizes, resized_targets

    def compute_loss(self, images: Sequence[Tensor], targets: Sequence[TargetDict]) -> TrainStepOutput:
        features, sizes, _, targets = self._prepare(images, targets)
        proposals, rpn_losses = self.network.rpn(features, sizes, targets)
        roi_losses = self.network.roi_head.losses(features[:4], proposals, targets)
        losses = {**rpn_losses, **roi_losses}
        return TrainStepOutput(total_loss=sum(losses.values()), losses=losses)

    @staticmethod
    def _restore_coordinates(boxes, resized, original):
        rh, rw = resized
        oh, ow = original
        return boxes * boxes.new_tensor((ow / rw, oh / rh, ow / rw, oh / rh))

    @torch.no_grad()
    def propose(self, images: Sequence[Tensor]) -> list[Tensor]:
        """Return RPN proposals in original coordinates for validation recall."""
        return self._run_in_eval_mode(lambda: self._propose(images))

    def _propose(self, images: Sequence[Tensor]) -> list[Tensor]:
        features, sizes, originals, _ = self._prepare(images)
        proposals, _ = self.network.rpn(features, sizes)
        return [
            self._restore_coordinates(boxes, resized, original)
            for boxes, resized, original in zip(proposals, sizes, originals)
        ]

    @torch.no_grad()
    def predict(
        self, images: Sequence[Tensor], *, score_thresh: float | None = None
    ) -> list[DetectionPrediction]:
        return self._run_in_eval_mode(lambda: self._predict(images, score_thresh))

    def _predict(
        self, images: Sequence[Tensor], score_thresh: float | None
    ) -> list[DetectionPrediction]:
        features, sizes, originals, _ = self._prepare(images)
        proposals, _ = self.network.rpn(features, sizes)
        config = self.model_config
        detections = self.network.roi_head.detections(
            features[:4], proposals, sizes,
            config.score_thresh if score_thresh is None else float(score_thresh),
            config.nms_thresh, config.detections_per_img,
        )
        return [
            DetectionPrediction(
                boxes=self._restore_coordinates(boxes, resized, original),
                scores=scores, labels=labels,
            )
            for (boxes, scores, labels), resized, original in zip(detections, sizes, originals)
        ]
