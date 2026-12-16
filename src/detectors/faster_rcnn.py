"""Faster R-CNN adapter (two-stage anchor-based baseline family)."""

from __future__ import annotations

from torch import nn

from src.config.model import ModelConfig
from src.detectors.base import BaseDetectorAdapter
from src.detectors.faster_rcnn_local import LOCAL_FASTER_RCNN_VARIANT, LocalFasterRCNNAdapter
from src.detectors.registry import register_detector
from src.detectors.torchvision_base import TorchvisionDetectionAdapter


def _build_torchvision_faster_rcnn(model_config: ModelConfig) -> nn.Module:
    try:
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            FasterRCNN_ResNet50_FPN_V2_Weights,
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
            fasterrcnn_resnet50_fpn,
            fasterrcnn_resnet50_fpn_v2,
        )
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    except ImportError as exc:
        raise ImportError(
            "FasterRCNNAdapter requires `torchvision`. Install with `uv sync --group train`."
        ) from exc

    variant_map = {
        "resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
        "resnet50_fpn": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.DEFAULT),
        "mobilenet_v3_large_fpn": (
            fasterrcnn_mobilenet_v3_large_fpn,
            FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
        ),
    }
    variant = model_config.variant.lower()
    if variant not in variant_map:
        raise ValueError(
            f"Unsupported Faster R-CNN variant {model_config.variant!r}. "
            f"Supported: {sorted(variant_map)}"
        )
    builder, default_weights = variant_map[variant]

    weights = default_weights if model_config.pretrained else None
    kwargs: dict = {
        "weights": weights,
        "min_size": model_config.min_size,
        "max_size": model_config.max_size,
        "box_score_thresh": model_config.score_thresh,
        "box_nms_thresh": model_config.nms_thresh,
        "box_detections_per_img": model_config.detections_per_img,
    }
    if weights is None:
        kwargs["weights_backbone"] = "DEFAULT" if model_config.pretrained_backbone else None
        kwargs["num_classes"] = model_config.num_classes + 1
    if model_config.trainable_backbone_layers is not None and (
        model_config.pretrained or model_config.pretrained_backbone
    ):
        kwargs["trainable_backbone_layers"] = model_config.trainable_backbone_layers

    detector = builder(**kwargs)
    if weights is not None:
        in_features = detector.roi_heads.box_predictor.cls_score.in_features
        detector.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            model_config.num_classes + 1,
        )
    return detector


class FasterRCNNAdapter(TorchvisionDetectionAdapter):
    """Two-stage Faster R-CNN detector supporting R50-FPN, R50-FPN-v2 and MobileNetV3-FPN."""

    def __init__(self, model_config: ModelConfig, *, detector: nn.Module | None = None) -> None:
        super().__init__(
            model_config,
            detector if detector is not None else _build_torchvision_faster_rcnn(model_config),
        )


@register_detector("faster_rcnn")
def build_faster_rcnn(model_config: ModelConfig) -> BaseDetectorAdapter:
    if model_config.variant.lower() == LOCAL_FASTER_RCNN_VARIANT:
        return LocalFasterRCNNAdapter(model_config)
    return FasterRCNNAdapter(model_config)
