"""RetinaNet classification and box regression subnets shared across P3-P7."""

from __future__ import annotations

import math

from torch import Tensor, nn


class RetinaNetHead(nn.Module):
    """Predict A*K class logits and A*4 box deltas at every pyramid location."""

    level_names = ("p3", "p4", "p5", "p6", "p7")

    def __init__(
        self,
        num_classes: int,
        num_anchors: int,
        in_channels: int = 256,
        prior_probability: float = 0.01,
        num_convs: int = 4,
    ) -> None:
        """Build two four-layer subnets without normalization, as in the RetinaNet paper."""
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive and exclude background")
        if num_anchors <= 0 or in_channels <= 0 or num_convs <= 0:
            raise ValueError("num_anchors, in_channels and num_convs must be positive")
        if not 0 < prior_probability < 1:
            raise ValueError("prior_probability must be between 0 and 1")
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.cls_subnet = self._make_subnet(in_channels, num_convs)
        self.box_subnet = self._make_subnet(in_channels, num_convs)
        self.cls_logits = nn.Conv2d(
            in_channels, num_anchors * num_classes, kernel_size=3, padding=1,
        )
        self.box_deltas = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=3, padding=1)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        # Start every anchor with a low foreground probability (paper Section 4.1).
        bias = -math.log((1 - prior_probability) / prior_probability)
        nn.init.constant_(self.cls_logits.bias, bias)

    @staticmethod
    def _make_subnet(in_channels: int, num_convs: int) -> nn.Sequential:
        """Build num_convs 3x3 convolutions, each followed by ReLU."""
        layers = []
        for _ in range(num_convs):
            layers.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def forward(self, features: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Return per-level [B, A*K, H, W] logits and [B, A*4, H, W] deltas."""
        class_logits = {}
        box_deltas = {}
        for name in self.level_names:
            feature = features[name]
            class_logits[name] = self.cls_logits(self.cls_subnet(feature))
            # Keep box deltas in float32 under AMP before exp() in decoding.
            box_deltas[name] = self.box_deltas(self.box_subnet(feature)).float()
        return class_logits, box_deltas
