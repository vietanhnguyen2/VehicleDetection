"""Region proposal network for the local Faster R-CNN."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.faster_rcnn.geometry import (
    RPN_WEIGHTS,
    STRIDES,
    anchor_grid,
    clip_boxes,
    decode_boxes,
    encode_boxes,
    match_boxes,
    sample_boxes,
    usable_boxes,
)


class RegionProposalNetwork(nn.Module):
    def __init__(self, channels: int, sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.sizes = sizes
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.objectness = nn.Conv2d(channels, 3, 1)
        self.regression = nn.Conv2d(channels, 12, 1)
        for layer in (self.conv, self.objectness, self.regression):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    @torch.no_grad()
    def proposals(self, levels, image_size, *, training: bool) -> Tensor:
        from torchvision.ops import batched_nms

        boxes_all, scores_all, levels_all = [], [], []
        limit = 2000 if training else 1000
        for level, (logits, deltas, anchors, valid) in enumerate(levels):
            indices = torch.where(valid)[0]
            top = logits[indices].float().topk(min(limit, len(indices))).indices
            indices = indices[top]
            boxes = decode_boxes(anchors[indices], deltas[indices], RPN_WEIGHTS)
            scores = logits[indices].float().sigmoid()
            finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores)
            boxes = clip_boxes(boxes, image_size)
            keep = finite & usable_boxes(boxes, minimum=1.0)
            boxes_all.append(boxes[keep])
            scores_all.append(scores[keep])
            levels_all.append(torch.full_like(indices[keep], level))
        boxes, scores, ids = map(torch.cat, (boxes_all, scores_all, levels_all))
        return boxes[batched_nms(boxes, scores, ids, 0.7)[:limit]]

    @staticmethod
    def image_losses(levels, target):
        scores, deltas, anchors, valid = map(torch.cat, zip(*levels))
        scores, deltas, anchors = scores[valid], deltas[valid], anchors[valid]
        matches, labels = match_boxes(
            anchors, target, foreground_iou=0.7, background_iou=0.3, keep_best=True
        )
        positive, negative = sample_boxes(labels, 256, 0.5)
        sampled = torch.cat((positive, negative))
        objectness = F.binary_cross_entropy_with_logits(
            scores[sampled].float(), labels[sampled].float(), reduction="sum"
        )
        box_targets = encode_boxes(anchors[positive], target[matches[positive]], RPN_WEIGHTS)
        regression = F.smooth_l1_loss(
            deltas[positive].float(), box_targets, beta=1 / 9, reduction="sum"
        )
        return objectness, regression, len(sampled)

    def forward(self, features, image_sizes, targets=None):
        records = []
        for feature, stride, size in zip(features, STRIDES, self.sizes):
            hidden = F.relu(self.conv(feature))
            logits = self.objectness(hidden).permute(0, 2, 3, 1).flatten(1)
            deltas = self.regression(hidden).permute(0, 2, 3, 1).reshape(len(feature), -1, 4)
            anchors, centers = anchor_grid(*feature.shape[-2:], stride, size, feature.device)
            records.append((logits, deltas, anchors, centers))

        proposals, loss_objectness, loss_box = [], [], []
        sampled_total = 0
        for image_index, (height, width) in enumerate(image_sizes):
            levels = [
                (logits[image_index], deltas[image_index], anchors,
                 (centers[:, 0] < width) & (centers[:, 1] < height))
                for logits, deltas, anchors, centers in records
            ]
            proposals.append(self.proposals(levels, (height, width), training=targets is not None))
            if targets is not None:
                objectness, regression, sampled = self.image_losses(levels, targets[image_index]["boxes"])
                loss_objectness.append(objectness)
                loss_box.append(regression)
                sampled_total += sampled
        if targets is None:
            return proposals, {}
        return proposals, {
            "loss_objectness": torch.stack(loss_objectness).sum() / max(sampled_total, 1),
            "loss_rpn_box_reg": torch.stack(loss_box).sum() / max(sampled_total, 1),
        }
