"""Shared IoU and class-wise non-maximum suppression for XYXY boxes."""

import torch


def box_iou(boxes1, boxes2):
    """Return pairwise IoU for continuous XYXY boxes, using float32 for half inputs."""
    if not boxes1.is_floating_point() or boxes1.dtype in (torch.float16, torch.bfloat16):
        boxes1 = boxes1.float()
    if not boxes2.is_floating_point() or boxes2.dtype in (torch.float16, torch.bfloat16):
        boxes2 = boxes2.float()

    # [N, 1, 2] and [1, M, 2] broadcast over every pair of boxes.
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]

    size1 = (boxes1[:, 2:] - boxes1[:, :2]).clamp_min(0)
    size2 = (boxes2[:, 2:] - boxes2[:, :2]).clamp_min(0)
    area1 = size1[:, 0] * size1[:, 1]
    area2 = size2[:, 0] * size2[:, 1]
    union = area1[:, None] + area2[None, :] - intersection

    # A zero-area union has IoU 0. Avoid dividing by zero without changing
    # valid small unions by adding an arbitrary epsilon to every denominator.
    safe_union = torch.where(union > 0, union, torch.ones_like(union))
    return intersection / safe_union


@torch.no_grad()
def nms(boxes, scores, iou_threshold):
    """Keep the highest-scoring boxes of one class; suppress IoU above the threshold."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if boxes.device != scores.device:
        raise ValueError("boxes and scores must be on the same device")

    order = scores.argsort(descending=True, stable=True)
    keep = []
    while order.numel() > 0:
        # Accept the highest-scoring remaining box as a detection.
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break

        # Compare the chosen box with the remaining boxes in this class.
        remaining = order[1:]
        overlaps = box_iou(boxes[current].unsqueeze(0), boxes[remaining])[0]

        # Discard overlapping lower-score boxes, then repeat on survivors.
        # A suppressed box never gets a turn to suppress other boxes.
        order = remaining[overlaps <= iou_threshold]

    if not keep:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    return torch.stack(keep)


@torch.no_grad()
def batched_nms(boxes, scores, labels, iou_threshold):
    """Run NMS per class, then sort all surviving boxes by score."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if labels.shape != scores.shape or labels.dtype != torch.int64:
        raise ValueError("labels must have shape [N] and dtype torch.int64")
    if boxes.device != scores.device or labels.device != boxes.device:
        raise ValueError("boxes, scores and labels must be on the same device")
    kept_per_class = []
    for class_id in labels.unique():
        # Gather original indices of candidates belonging to only this class.
        class_indices = (labels == class_id).nonzero(as_tuple=True)[0]
        local_keep = nms(boxes[class_indices], scores[class_indices], iou_threshold)

        # nms indices refer to the class subset; map them back to the full input.
        kept_per_class.append(class_indices[local_keep])

    if not kept_per_class:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    # Merge classes, then rank ALL surviving detections by score. Sorting
    # indices first also makes equal-score output ties follow input order.
    keep = torch.cat(kept_per_class).sort().values
    return keep[scores[keep].argsort(descending=True, stable=True)]
