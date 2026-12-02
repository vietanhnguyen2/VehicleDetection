"""FCOS adapter (one-stage anchor-free baseline family)."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.config.model import ModelConfig
from src.models.registry import register_detector
from src.models.torchvision_base import TorchvisionDetectionAdapter


def _replace_fcos_classification_predictor(detector: nn.Module, num_classes_with_bg: int) -> None:
    """Replace only the final classification conv so pretrained COCO tower weights stay intact."""
    cls_head = detector.head.classification_head
    in_channels = cls_head.cls_logits.in_channels
    num_anchors = cls_head.num_anchors
    new_logits = nn.Conv2d(
        in_channels,
        num_anchors * num_classes_with_bg,
        kernel_size=3,
        stride=1,
        padding=1,
    )
    nn.init.normal_(new_logits.weight, mean=0.0, std=0.01)
    prior_prob = 0.01
    nn.init.constant_(new_logits.bias, -math.log((1.0 - prior_prob) / prior_prob))
    cls_head.cls_logits = new_logits
    cls_head.num_classes = num_classes_with_bg


def _build_torchvision_fcos(model_config: ModelConfig) -> nn.Module:
    try:
        from torchvision.models.detection import (
            FCOS_ResNet50_FPN_Weights,
            fcos_resnet50_fpn,
        )
    except ImportError as exc:
        raise ImportError(
            "FCOSAdapter requires `torchvision`. Install with `uv sync --group train`."
        ) from exc

    variant = model_config.variant.lower()
    if variant not in {"resnet50_fpn", "default"}:
        raise ValueError(
            f"Unsupported FCOS variant {model_config.variant!r}. Supported: ['resnet50_fpn']"
        )

    weights = FCOS_ResNet50_FPN_Weights.DEFAULT if model_config.pretrained else None
    kwargs: dict = {
        "weights": weights,
        "min_size": model_config.min_size,
        "max_size": model_config.max_size,
        "score_thresh": model_config.score_thresh,
        "nms_thresh": model_config.nms_thresh,
        "detections_per_img": model_config.detections_per_img,
    }
    if "center_sampling_radius" in model_config.extra:
        kwargs["center_sampling_radius"] = float(model_config.extra["center_sampling_radius"])
    if "topk_candidates" in model_config.extra:
        kwargs["topk_candidates"] = int(model_config.extra["topk_candidates"])

    if weights is None:
        kwargs["weights_backbone"] = "DEFAULT" if model_config.pretrained_backbone else None
        kwargs["num_classes"] = model_config.num_classes + 1
    if model_config.trainable_backbone_layers is not None and (
        model_config.pretrained or model_config.pretrained_backbone
    ):
        kwargs["trainable_backbone_layers"] = model_config.trainable_backbone_layers

    detector = fcos_resnet50_fpn(**kwargs)
    if weights is not None:
        _replace_fcos_classification_predictor(detector, model_config.num_classes + 1)
    return detector


@register_detector("fcos")
class FCOSAdapter(TorchvisionDetectionAdapter):
    """One-stage anchor-free FCOS detector adapter."""

    def __init__(self, model_config: ModelConfig, *, detector: nn.Module | None = None) -> None:
        super().__init__(
            model_config,
            detector if detector is not None else _build_torchvision_fcos(model_config),
        )
        # Ensure float32 buffer reference works cleanly even before first forward
        self.register_buffer("_adapter_version", torch.tensor(1, dtype=torch.int64), persistent=False)
