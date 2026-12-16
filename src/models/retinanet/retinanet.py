"""RetinaNet architecture: ResNet-50, FPN P3-P7 and the shared RetinaNet head."""

from __future__ import annotations

from torch import Tensor, nn

from src.models.backbones.fpn import FPN
from src.models.backbones.resnet50 import ResNet50
from src.models.retinanet.head import RetinaNetHead


class RetinaNet(nn.Module):
    """Combine ResNet-50, FPN and the RetinaNet classification/box subnets."""

    def __init__(
        self,
        num_classes: int,
        num_anchors: int = 9,
        pretrained_backbone: bool = False,
        prior_probability: float = 0.01,
        progress: bool = True,
    ) -> None:
        """Build RetinaNet with optional ImageNet weights for the backbone only."""
        super().__init__()
        self.backbone = ResNet50(pretrained=pretrained_backbone, progress=progress)
        self.fpn = FPN()
        self.head = RetinaNetHead(
            num_classes=num_classes,
            num_anchors=num_anchors,
            in_channels=self.fpn.out_channels,
            prior_probability=prior_probability,
        )

    def forward(
        self, images: Tensor,
    ) -> tuple[tuple[dict[str, Tensor], dict[str, Tensor]], dict[str, Tensor]]:
        """Map normalized, padded [B, 3, H, W] images to raw predictions and P3-P7."""
        features = self.fpn(self.backbone(images))
        return self.head(features), features
