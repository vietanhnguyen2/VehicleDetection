"""Region proposal network head shared across pyramid levels."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class RPNHead(nn.Module):
    """Predict objectness logits and box deltas for each anchor on every level."""

    def __init__(self, channels: int, num_anchors: int = 3) -> None:
        """Build a 3x3 conv followed by 1x1 objectness and regression convs."""
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.objectness = nn.Conv2d(channels, num_anchors, 1)
        self.regression = nn.Conv2d(channels, 4 * num_anchors, 1)
        for layer in (self.conv, self.objectness, self.regression):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features: tuple[Tensor, ...]) -> tuple[list[Tensor], list[Tensor]]:
        """Return per-level logits [B, H*W*A] and deltas [B, H*W*A, 4], location-major."""
        logits, deltas = [], []
        for feature in features:
            hidden = F.relu(self.conv(feature))
            logits.append(self.objectness(hidden).permute(0, 2, 3, 1).flatten(1))
            deltas.append(self.regression(hidden).permute(0, 2, 3, 1).reshape(len(feature), -1, 4))
        return logits, deltas
