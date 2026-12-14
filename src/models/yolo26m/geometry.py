import math

import torch

from src.ops.points import generate_points

"""Build grid centers for P3, P4, and P5 in the same order as the head.
Return points [A, 2] in input-image pixels and strides [A, 1],
where A is the total number of prediction points.
"""
def make_points(features, strides=(8, 16, 32)):
    points_by_level = []
    strides_by_level = []
    for feature, stride in zip(features, strides):
        height, width = feature.shape[-2:]
        points = generate_points(height, width, stride, device=feature.device)
        points_by_level.append(points)
        strides_by_level.append(points.new_full((height * width, 1), stride))
    return torch.cat(points_by_level), torch.cat(strides_by_level)

"""Decode distances from each grid point to the four box edges.
The input [B, 4, A] stores distances in this order: left, top, right,
and bottom (LTRB). Distances are in grid cells, so multiply them by
stride to get pixels. The grid points are already in pixels.
Return [B, A, 4] boxes in (x1, y1, x2, y2) order.
"""
def decode_boxes(raw_boxes, points, point_strides):
    distances = raw_boxes.transpose(1, 2) * point_strides
    top_left = points - distances[..., :2]
    bottom_right = points + distances[..., 2:]
    return torch.cat((top_left, bottom_right), dim=-1)

def complete_iou(boxes_a, boxes_b, eps=1e-7):
    """Compare XYXY boxes by overlap, center distance, and shape."""
    boxes_a, boxes_b = boxes_a.float(), boxes_b.float()
    left_top_a, right_bottom_a = boxes_a.split(2, dim=-1)
    left_top_b, right_bottom_b = boxes_b.split(2, dim=-1)
    width_a, height_a = (right_bottom_a - left_top_a).unbind(dim=-1)
    width_b, height_b = (right_bottom_b - left_top_b).unbind(dim=-1)
    height_a = height_a + eps
    height_b = height_b + eps

    intersection_size = (
        torch.minimum(right_bottom_a, right_bottom_b)
        - torch.maximum(left_top_a, left_top_b)
    ).clamp_min(0)
    intersection = intersection_size.prod(dim=-1)
    union = width_a * height_a + width_b * height_b - intersection
    iou = intersection / (union + eps)

    enclosing_size = (
        torch.maximum(right_bottom_a, right_bottom_b)
        - torch.minimum(left_top_a, left_top_b)
    )
    diagonal_sq = enclosing_size.square().sum(dim=-1) + eps
    center_a = (left_top_a + right_bottom_a) * 0.5
    center_b = (left_top_b + right_bottom_b) * 0.5
    center_distance_sq = (center_a - center_b).square().sum(dim=-1)

    angle_difference = (width_a / height_a).atan() - (width_b / height_b).atan()
    shape_penalty = (4 / math.pi**2) * angle_difference.square()
    with torch.no_grad():
        shape_weight = shape_penalty / (1 - iou + shape_penalty + eps)
    return iou - center_distance_sq / diagonal_sq - shape_weight * shape_penalty
