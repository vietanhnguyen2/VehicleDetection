"""Shared prediction head reused from the standalone FCOS implementation."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class FCOSHead(nn.Module):
    """Predict class logits, pixel box distances and centerness logits on P3-P7."""

    level_names = ("p3", "p4", "p5", "p6", "p7")

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 256,
        prior_probability: float = 0.01,
        level_names: tuple[str, ...] = ("p3", "p4", "p5", "p6", "p7"),
    ) -> None:
        """Build shared towers for the requested foreground classes."""
        super().__init__()
        if in_channels <= 0 or in_channels % 32 != 0:
            raise ValueError("in_channels must be positive and divisible by 32 for GroupNorm")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive and exclude background")
        if not 0 < prior_probability < 1:
            raise ValueError("prior_probability must be between 0 and 1")
        if not level_names:
            raise ValueError("level_names must not be empty")
        self.level_names = tuple(level_names)

        self.cls_tower = self._make_tower(in_channels)
        self.box_tower = self._make_tower(in_channels)

        self.cls_logits = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)
        self.box_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        # Learn a separate regression scale for each pyramid level.
        self.scales = nn.Parameter(torch.ones(len(self.level_names)))

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        # Start with a low foreground probability to account for background.
        bias = math.log(prior_probability / (1 - prior_probability))
        nn.init.constant_(self.cls_logits.bias, bias)

    def _make_tower(self, in_channels: int) -> nn.Sequential:
        """Build four convolution blocks with GroupNorm and ReLU."""
        layers = []
        for _ in range(4):
            layers.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def forward(
        self, features: dict[str, Tensor],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        """Return three dictionaries with C/4/1 channels on each level."""
        class_logits = {}
        box_regression = {}
        centerness_logits = {}

        for index, name in enumerate(self.level_names):
            feature = features[name]
            cls_feature = self.cls_tower(feature)
            box_feature = self.box_tower(feature)

            class_logits[name] = self.cls_logits(cls_feature)
            centerness_logits[name] = self.centerness(cls_feature)

            # Keep positive l/t/r/b distances in float32 under AMP.
            raw_regression = self.box_pred(box_feature).float()
            box_regression[name] = torch.exp(self.scales[index] * raw_regression)

        return class_logits, box_regression, centerness_logits
