"""Multi-scale pooling, proposal supervision and final detection selection."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.faster_rcnn.geometry import (
    ROI_WEIGHTS,
    STRIDES,
    clip_boxes,
    decode_boxes,
    encode_boxes,
    match_boxes,
    sample_boxes,
    usable_boxes,
)


def pool_rois(features: tuple[Tensor, ...], proposals: list[Tensor]) -> Tensor:
    from torchvision.ops import roi_align

    boxes = torch.cat(proposals)
    if not len(boxes):
        return features[0].new_empty((0, features[0].shape[1], 7, 7))
    batch_ids = torch.cat([box.new_full((len(box), 1), index) for index, box in enumerate(proposals)])
    rois = torch.cat((batch_ids, boxes), dim=1).float()
    sizes = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1).sqrt()
    levels = (4 + (sizes / 224).log2()).floor().clamp(2, 5).long()

    pooled, indices = [], []
    for level, (feature, stride) in enumerate(zip(features, STRIDES), start=2):
        selected = torch.where(levels == level)[0]
        if len(selected):
            pooled.append(roi_align(
                feature.float(), rois[selected], (7, 7),
                spatial_scale=1.0 / stride, sampling_ratio=2, aligned=True,
            ))
            indices.append(selected)
    return torch.cat(pooled)[torch.cat(indices).argsort()]


class RoIHead(nn.Module):
    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes + 1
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

    def forward(self, features, proposals):
        hidden = F.relu(self.fc1(pool_rois(features, proposals).flatten(1)))
        hidden = F.relu(self.fc2(hidden))
        return self.classifier(hidden), self.regression(hidden).reshape(-1, self.num_classes, 4)

    @staticmethod
    @torch.no_grad()
    def training_samples(proposals, targets):
        samples, labels_all, regression_all = [], [], []
        for proposal, target in zip(proposals, targets):
            gt = target["boxes"]
            candidates = torch.cat((proposal, gt))
            matched, labels = match_boxes(candidates, gt, foreground_iou=0.5, background_iou=0.5)
            positive, negative = sample_boxes(labels, 512, 0.25)
            sample = candidates[torch.cat((positive, negative))]
            # RoI labels reserve 0 for background. The public contract is zero-based.
            class_ids = target["labels"][matched[positive]] + 1
            labels_all.append(torch.cat((class_ids, labels[negative])))
            regression_all.append(encode_boxes(candidates[positive], gt[matched[positive]], ROI_WEIGHTS))
            samples.append(sample)
        return samples, torch.cat(labels_all), torch.cat(regression_all)

    def losses(self, features, proposals, targets):
        samples, labels, box_targets = self.training_samples(proposals, targets)
        logits, deltas = self(features, samples)
        positive = torch.where(labels > 0)[0]
        normalizer = max(len(labels), 1)
        return {
            "loss_classifier": F.cross_entropy(logits.float(), labels, reduction="sum") / normalizer,
            "loss_box_reg": F.smooth_l1_loss(
                deltas[positive, labels[positive]].float(), box_targets, beta=1 / 9, reduction="sum"
            ) / normalizer,
        }

    def detections(self, features, proposals, sizes, score_threshold, nms_threshold, limit):
        from torchvision.ops import batched_nms

        logits, deltas = self(features, proposals)
        counts = [len(boxes) for boxes in proposals]
        results = []
        for boxes, scores, offsets, size in zip(
            proposals, logits.float().softmax(dim=-1).split(counts), deltas.split(counts), sizes
        ):
            scores = scores[:, 1:].flatten()
            foreground_boxes = decode_boxes(boxes[:, None, :], offsets[:, 1:], ROI_WEIGHTS).flatten(0, 1)
            labels = torch.arange(self.num_classes - 1, device=boxes.device).repeat(len(boxes))
            finite = torch.isfinite(foreground_boxes).all(dim=1)
            foreground_boxes = clip_boxes(foreground_boxes, size)
            valid = (scores > score_threshold) & finite & usable_boxes(foreground_boxes)
            boxes, scores, labels = foreground_boxes[valid], scores[valid], labels[valid]
            keep = batched_nms(boxes, scores, labels, nms_threshold)[:limit]
            results.append((boxes[keep], scores[keep], labels[keep]))
        return results
