"""ResNet-50 with an FPN over P2-P6, an RPN head and a RoI box head (Ren et al., 2015)."""

from __future__ import annotations

from functools import partial

import torch.nn.functional as F
from torch import Tensor, nn

from src.models.backbones.resnet50 import ResNet50
from src.models.faster_rcnn.roi_head import RoIHead
from src.models.faster_rcnn.rpn import RPNHead

# Feature strides of P2-P6; RoI pooling uses P2-P5.
STRIDES = (4, 8, 16, 32, 64)


class FasterRCNN(nn.Module):
    """Hold the layers of the two-stage detector; the detector runs the stages.

    `features` returns P2-P6, `rpn` scores anchors on every level and
    `roi_head` classifies and refines proposals pooled from P2-P5.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        num_anchors: int = 3,
        pretrained_backbone: bool = False,
        group_norm_backbone: bool = False,
        progress: bool = True,
    ) -> None:
        """Build the backbone (BatchNorm, or GroupNorm(32) for training from scratch) and heads."""
        super().__init__()
        norm_layer = partial(nn.GroupNorm, 32) if group_norm_backbone else nn.BatchNorm2d
        self.backbone = ResNet50(
            pretrained=pretrained_backbone, progress=progress,
            norm_layer=norm_layer, return_c2=True,
        )
        self.lateral = nn.ModuleList(nn.Conv2d(channels, 256, 1) for channels in (256, 512, 1024, 2048))
        self.pyramid = nn.ModuleList(nn.Conv2d(256, 256, 3, padding=1) for _ in self.lateral)
        for layer in (*self.lateral, *self.pyramid):
            nn.init.kaiming_uniform_(layer.weight, a=1)
            nn.init.zeros_(layer.bias)
        self.rpn = RPNHead(256, num_anchors)
        self.roi_head = RoIHead(256, num_classes, strides=STRIDES[:4])

    def features(self, images: Tensor) -> tuple[Tensor, ...]:
        """Return P2-P6 with 256 channels; P6 is a stride-2 subsample of P5."""
        maps = self.backbone(images)
        lateral = [layer(maps[f"c{level}"]) for level, layer in enumerate(self.lateral, start=2)]
        for index in (2, 1, 0):
            lateral[index] = lateral[index] + F.interpolate(
                lateral[index + 1], size=lateral[index].shape[-2:], mode="nearest"
            )
        pyramid = tuple(layer(feature) for layer, feature in zip(self.pyramid, lateral))
        return (*pyramid, F.max_pool2d(pyramid[-1], kernel_size=1, stride=2))
