"""Multi-scale RoIAlign pooling and the two-FC box head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def pool_rois(
    features: tuple[Tensor, ...], proposals: list[Tensor], strides: tuple[int, ...],
) -> Tensor:
    """Pool 7x7 features per proposal from P2-P5, picking the level by box size (FPN eq. 1)."""
    from torchvision.ops import roi_align

    boxes = torch.cat(proposals)
    if not len(boxes):
        return features[0].new_empty((0, features[0].shape[1], 7, 7))
    batch_ids = torch.cat([box.new_full((len(box), 1), index) for index, box in enumerate(proposals)])
    rois = torch.cat((batch_ids, boxes), dim=1).float()
    sizes = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1).sqrt()
    levels = (4 + (sizes / 224).log2()).floor().clamp(2, 5).long()

    pooled, indices = [], []
    for level, (feature, stride) in enumerate(zip(features, strides), start=2):
        selected = torch.where(levels == level)[0]
        if len(selected):
            pooled.append(roi_align(
                feature.float(), rois[selected], (7, 7),
                spatial_scale=1.0 / stride, sampling_ratio=2, aligned=True,
            ))
            indices.append(selected)
    return torch.cat(pooled)[torch.cat(indices).argsort()]


class RoIHead(nn.Module):
    """Classify pooled proposals (background is class 0) and regress per-class box deltas."""

    def __init__(self, channels: int, num_classes: int, strides: tuple[int, ...] = (4, 8, 16, 32)):
        """Build two 1024-d FC layers, a classifier and a class-specific box regressor."""
        super().__init__()
        self.num_classes = num_classes + 1
        self.strides = strides
        self.fc1 = nn.Linear(channels * 7 * 7, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.classifier = nn.Linear(1024, self.num_classes)
        self.regression = nn.Linear(1024, 4 * self.num_classes)
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.normal_(self.regression.weight, std=0.001)
        nn.init.zeros_(self.classifier.bias)
        nn.init.zeros_(self.regression.bias)

    def forward(self, features: tuple[Tensor, ...], proposals: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Return class logits [N, C+1] and box deltas [N, C+1, 4] for all proposals."""
        hidden = F.relu(self.fc1(pool_rois(features, proposals, self.strides).flatten(1)))
        hidden = F.relu(self.fc2(hidden))
        return self.classifier(hidden), self.regression(hidden).reshape(-1, self.num_classes, 4)
