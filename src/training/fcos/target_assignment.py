"""Assign canonical XYXY boxes and zero-based labels to FCOS points."""

import math

import torch

from src.ops.points import compute_centerness, compute_ltrb, generate_points


class TargetAssigner:
    """Match each feature point to the smallest valid ground-truth box."""

    level_names = ("p3", "p4", "p5", "p6", "p7")
    strides = (8, 16, 32, 64, 128)
    regression_ranges = ((0, 64), (64, 128), (128, 256), (256, 512), (512, float("inf")))

    def __init__(
        self,
        num_classes: int,
        center_sampling_radius: float = 0.0,
        *,
        level_names: tuple[str, ...] = ("p3", "p4", "p5", "p6", "p7"),
        strides: tuple[int, ...] = (8, 16, 32, 64, 128),
        regression_ranges: tuple[tuple[float, float], ...] = (
            (0, 64),
            (64, 128),
            (128, 256),
            (256, 512),
            (512, float("inf")),
        ),
    ) -> None:
        """Set the class count, pyramid geometry and optional center sampling radius."""
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if not math.isfinite(center_sampling_radius) or center_sampling_radius < 0:
            raise ValueError("center_sampling_radius must be finite and nonnegative")
        if not (len(level_names) == len(strides) == len(regression_ranges)) or not level_names:
            raise ValueError("level_names, strides and regression_ranges must match and be non-empty")
        self.num_classes = num_classes
        self.center_sampling_radius = center_sampling_radius
        self.level_names = tuple(level_names)
        self.strides = tuple(strides)
        self.regression_ranges = tuple(regression_ranges)

    @torch.no_grad()
    def __call__(self, features, targets, image_sizes):
        """Return labels, pixel distances and centerness in P3-P7 row order."""
        levels = [features[name] for name in self.level_names]
        batch_size = levels[0].shape[0]
        device = levels[0].device
        if len(targets) != batch_size or len(image_sizes) != batch_size:
            raise ValueError("targets and image_sizes must match the feature batch size")
        if any(
            level.ndim != 4 or level.shape[0] != batch_size or level.device != device
            for level in levels
        ):
            raise ValueError("FPN features must be [B, C, H, W] on the same device")

        points_per_level = [
            generate_points(*level.shape[-2:], stride, device=device)
            for level, stride in zip(levels, self.strides)
        ]
        counts = tuple(len(points) for points in points_per_level)
        labels = torch.zeros((batch_size, sum(counts)), dtype=torch.int64, device=device)
        regression = torch.zeros((batch_size, sum(counts), 4), device=device)
        centerness = torch.zeros((batch_size, sum(counts)), device=device)

        for image_index, (target, (height, width)) in enumerate(zip(targets, image_sizes)):
            if height <= 0 or width <= 0:
                raise ValueError("image_sizes must contain positive height and width")
            boxes = target["boxes"].to(device=device, dtype=torch.float32)
            gt_labels = target["labels"].to(device=device)
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("boxes must have shape [G, 4]")
            if gt_labels.shape != (len(boxes),) or gt_labels.dtype != torch.int64:
                raise ValueError("labels must be int64 [G] matching boxes")
            if not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
                raise ValueError("boxes must be finite XYXY boxes with positive size")
            if ((gt_labels < 0) | (gt_labels >= self.num_classes)).any():
                raise ValueError("labels must be zero-based foreground class IDs")

            sizes = boxes[:, 2:] - boxes[:, :2]
            areas = sizes[:, 0] * sizes[:, 1]
            offset = 0
            for points, stride, (lower, upper) in zip(
                points_per_level, self.strides, self.regression_ranges
            ):
                end = offset + len(points)
                level_labels = labels[image_index, offset:end]
                valid = (points[:, 0] < width) & (points[:, 1] < height)
                level_labels[~valid] = -1

                if len(boxes):
                    distances = compute_ltrb(points, boxes)
                    inside = distances.min(dim=-1).values > 0
                    max_distance = distances.max(dim=-1).values
                    candidates = inside & (max_distance >= lower) & (max_distance <= upper)
                    candidates &= valid[:, None]

                    if self.center_sampling_radius > 0:
                        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                        radius = self.center_sampling_radius * stride
                        center_boxes = torch.cat(
                            (
                                torch.maximum(centers - radius, boxes[:, :2]),
                                torch.minimum(centers + radius, boxes[:, 2:]),
                            ),
                            dim=-1,
                        )
                        candidates &= compute_ltrb(points, center_boxes).min(dim=-1).values > 0

                    candidate_areas = areas[None, :].expand(len(points), -1)
                    candidate_areas = candidate_areas.masked_fill(~candidates, float("inf"))
                    min_area, matched_gt = candidate_areas.min(dim=1)
                    positive = torch.isfinite(min_area)
                    point_indices = positive.nonzero(as_tuple=True)[0]
                    chosen_gt = matched_gt[positive]
                    chosen_distances = distances[point_indices, chosen_gt]

                    # Only internal loss labels reserve zero for background.
                    level_labels[positive] = gt_labels[chosen_gt] + 1
                    regression[image_index, offset:end][positive] = chosen_distances
                    centerness[image_index, offset:end][positive] = compute_centerness(
                        chosen_distances
                    )
                offset = end

        return {
            "labels": labels,
            "regression": regression,
            "centerness": centerness,
            "positive_mask": labels > 0,
            "points": torch.cat(points_per_level),
            "num_points_per_level": counts,
        }
