"""FCOS architecture reused from the standalone implementation."""

from __future__ import annotations

from torch import Tensor, nn

from src.models.backbones.fpn import FPN
from src.models.backbones.resnet50 import ResNet50
from src.models.fcos.head import FCOSHead


class FCOS(nn.Module):
    """Combine ResNet-50, FPN and the shared FCOS prediction head."""

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        prior_probability: float = 0.01,
        progress: bool = True,
        *,
        use_p2: bool = False,
    ) -> None:
        """Build FCOS with optional ImageNet weights for the backbone only."""
        super().__init__()
        self.use_p2 = bool(use_p2)
        self.backbone = ResNet50(
            pretrained=pretrained_backbone,
            progress=progress,
            return_c2=self.use_p2,
        )
        self.fpn = FPN(use_p2=self.use_p2)
        self.head = FCOSHead(
            num_classes=num_classes,
            in_channels=self.fpn.out_channels,
            prior_probability=prior_probability,
            level_names=self.fpn.level_names,
        )

    def forward(
        self, images: Tensor,
    ) -> tuple[tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]], dict[str, Tensor]]:
        """Map normalized, padded [B, 3, H, W] images to raw predictions and P3-P7."""
        backbone_features = self.backbone(images)
        features = self.fpn(backbone_features)
        predictions = self.head(features)
        return predictions, features
