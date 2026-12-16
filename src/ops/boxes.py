"""Shared IoU, GIoU, box format conversion and class-wise NMS for detection boxes."""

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


def generalized_box_iou(boxes1, boxes2):
    """Return pairwise GIoU [N, M] for continuous XYXY boxes, using float32 for half inputs."""
    if not boxes1.is_floating_point() or boxes1.dtype in (torch.float16, torch.bfloat16):
        boxes1 = boxes1.float()
    if not boxes2.is_floating_point() or boxes2.dtype in (torch.float16, torch.bfloat16):
        boxes2 = boxes2.float()

    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]

    size1 = (boxes1[:, 2:] - boxes1[:, :2]).clamp_min(0)
    size2 = (boxes2[:, 2:] - boxes2[:, :2]).clamp_min(0)
    union = size1.prod(dim=-1)[:, None] + size2.prod(dim=-1)[None, :] - intersection
    iou = intersection / torch.where(union > 0, union, torch.ones_like(union))

    # The smallest enclosing box penalizes pairs that do not overlap.
    enclosing_size = (
        torch.maximum(boxes1[:, None, 2:], boxes2[None, :, 2:])
        - torch.minimum(boxes1[:, None, :2], boxes2[None, :, :2])
    ).clamp_min(0)
    enclosing = enclosing_size[..., 0] * enclosing_size[..., 1]
    safe_enclosing = torch.where(enclosing > 0, enclosing, torch.ones_like(enclosing))
    return iou - (enclosing - union) / safe_enclosing


def box_cxcywh_to_xyxy(boxes):
    """Convert [..., 4] center-size boxes to corners without clipping."""
    center, half_size = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat((center - half_size, center + half_size), dim=-1)


def box_xyxy_to_cxcywh(boxes):
    """Convert [..., 4] corner boxes to center-size boxes."""
    top_left, bottom_right = boxes[..., :2], boxes[..., 2:]
    return torch.cat(((top_left + bottom_right) / 2, bottom_right - top_left), dim=-1)


def xyxy_to_normalized_cxcywh(boxes, height, width):
    """Convert pixel [N, 4] XYXY boxes to center-size boxes normalized to [0, 1]."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    scale = boxes.new_tensor([float(width), float(height)] * 2)
    return (box_xyxy_to_cxcywh(boxes) / scale).clamp(0.0, 1.0)


def normalized_cxcywh_to_xyxy(boxes, height, width):
    """Convert normalized [N, 4] center-size boxes to pixel XYXY boxes clipped to the image."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    scale = boxes.new_tensor([float(width), float(height)] * 2)
    return torch.minimum((box_cxcywh_to_xyxy(boxes) * scale).clamp_min(0.0), scale)


def clip_boxes_to_image(boxes, image_size):
    """Clip [..., 4] XYXY boxes to an (height, width) image."""
    height, width = image_size
    limit = boxes.new_tensor((width, height, width, height))
    return torch.minimum(boxes.clamp_min(0), limit)


def usable_boxes(boxes, min_size=0.0):
    """Return a mask of finite boxes with positive sides of at least min_size."""
    sides = boxes[..., 2:] - boxes[..., :2]
    return torch.isfinite(boxes).all(dim=-1) & (sides > 0).all(dim=-1) & (sides >= min_size).all(dim=-1)


@torch.no_grad()
def nms(boxes, scores, iou_threshold, max_detections=None):
    """Keep the highest-scoring boxes of one class; suppress IoU above the threshold."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if boxes.device != scores.device:
        raise ValueError("boxes and scores must be on the same device")
    if max_detections is not None and (
        isinstance(max_detections, bool)
        or not isinstance(max_detections, int)
        or max_detections <= 0
    ):
        raise ValueError("max_detections must be None or a positive integer")

    device = boxes.device
    if len(boxes) == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)

    # Run the greedy Python loop on CPU to avoid per-iteration CUDA syncs while
    # preserving exact float32 IoU and tie-breaking semantics.
    boxes_cpu = boxes.detach().to(device="cpu")
    if not boxes_cpu.is_floating_point() or boxes_cpu.dtype in (torch.float16, torch.bfloat16):
        boxes_cpu = boxes_cpu.float()
    scores_cpu = scores.detach().to(device="cpu")

    x1 = boxes_cpu[:, 0]
    y1 = boxes_cpu[:, 1]
    x2 = boxes_cpu[:, 2]
    y2 = boxes_cpu[:, 3]
    areas = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)

    order = scores_cpu.argsort(descending=True, stable=True)
    keep = []
    while order.numel() > 0:
        # Accept the highest-scoring remaining box as a detection.
        current = int(order[0].item())
        keep.append(current)
        if (max_detections is not None and len(keep) >= max_detections) or order.numel() == 1:
            break

        # Compare the chosen box with the remaining boxes in this class.
        remaining = order[1:]
        inter_w = (
            torch.minimum(x2[current], x2[remaining]) - torch.maximum(x1[current], x1[remaining])
        ).clamp_min(0)
        inter_h = (
            torch.minimum(y2[current], y2[remaining]) - torch.maximum(y1[current], y1[remaining])
        ).clamp_min(0)
        intersection = inter_w * inter_h
        union = areas[current] + areas[remaining] - intersection
        safe_union = torch.where(union > 0, union, torch.ones_like(union))
        overlaps = intersection / safe_union

        # Discard overlapping lower-score boxes, then repeat on survivors.
        # A suppressed box never gets a turn to suppress other boxes.
        order = remaining[overlaps <= iou_threshold]

    return torch.tensor(keep, dtype=torch.int64, device=device)


@torch.no_grad()
def batched_nms(boxes, scores, labels, iou_threshold, max_detections=None):
    """Run NMS per class, then sort all surviving boxes by score."""
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if labels.shape != scores.shape or labels.dtype != torch.int64:
        raise ValueError("labels must have shape [N] and dtype torch.int64")
    if boxes.device != scores.device or labels.device != boxes.device:
        raise ValueError("boxes, scores and labels must be on the same device")
    if max_detections is not None and (
        isinstance(max_detections, bool)
        or not isinstance(max_detections, int)
        or max_detections <= 0
    ):
        raise ValueError("max_detections must be None or a positive integer")

    device = boxes.device
    if len(boxes) == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)

    # Transfer once to CPU so per-class indexing and NMS loops incur zero GPU syncs.
    boxes_cpu = boxes.detach().to(device="cpu")
    scores_cpu = scores.detach().to(device="cpu")
    labels_cpu = labels.detach().to(device="cpu")

    kept_per_class = []
    for class_id in labels_cpu.unique():
        # Gather original indices of candidates belonging to only this class.
        class_indices = (labels_cpu == class_id).nonzero(as_tuple=True)[0]
        local_keep = nms(
            boxes_cpu[class_indices],
            scores_cpu[class_indices],
            iou_threshold,
            max_detections=max_detections,
        )

        # nms indices refer to the class subset; map them back to the full input.
        kept_per_class.append(class_indices[local_keep])

    if not kept_per_class:
        return torch.empty((0,), dtype=torch.int64, device=device)

    # Merge classes, then rank ALL surviving detections by score. Sorting
    # indices first also makes equal-score output ties follow input order.
    keep = torch.cat(kept_per_class).sort().values
    keep = keep[scores_cpu[keep].argsort(descending=True, stable=True)]
    if max_detections is not None:
        keep = keep[:max_detections]
    return keep.to(device=device)
