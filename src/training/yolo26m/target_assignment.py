import torch

from src.models.yolo26m.geometry import complete_iou


def candidate_mask(points, gt_boxes, min_side=16.0, eps=1e-9):
    """Return a [num_boxes, num_points] mask for one image.

    Points and XYXY boxes are in pixels. Expand tiny sides around the
    box center for this check only. Keep the original boxes for loss.
    """
    top_left = gt_boxes[:, :2]
    bottom_right = gt_boxes[:, 2:]
    center = (top_left + bottom_right) * 0.5
    half_size = (bottom_right - top_left).clamp_min(min_side) * 0.5
    from_left_top = points[None, :, :] - (center - half_size)[:, None, :]
    from_right_bottom = (center + half_size)[:, None, :] - points[None, :, :]
    return (from_left_top > eps).all(dim=-1) & (from_right_bottom > eps).all(dim=-1)

def alignment_scores(class_logits, gt_labels, pairwise_ciou, candidates):
    """Score every labeled-box and prediction-point pair.

    class_logits: [num_points, num_classes] for one image.
    gt_labels: [num_boxes], with zero-based class IDs.
    pairwise_ciou and candidates: [num_boxes, num_points].
    """
    # For each labeled box, read only its class score at each point.
    class_probabilities = class_logits.float().sigmoid()[:, gt_labels].transpose(0, 1)
    box_quality = pairwise_ciou.float().clamp_min(0)
    scores = class_probabilities.pow(0.5) * box_quality.pow(6.0)
    return scores.masked_fill(~candidates, 0.0)

def select_positives(scores, pairwise_ciou, candidates, top_k, final_k=None):
    """Return the final positive mask after ranking and conflict resolution."""
    if scores.numel() == 0:
        return torch.zeros_like(candidates)

    # Rank points for each labeled box, then keep only eligible ones.
    num_points = scores.shape[1]
    ranked_indices = scores.topk(min(top_k, num_points), dim=1).indices
    selected = torch.zeros_like(candidates)
    selected.scatter_(1, ranked_indices, True)
    selected = selected & candidates

    # If several boxes claim a point, use the best overlap for that point.
    conflicts = selected.sum(dim=0) > 1
    overlaps = pairwise_ciou.clamp_min(0).masked_fill(~candidates, 0.0)
    best_box = overlaps.argmax(dim=0, keepdim=True)
    winners = torch.zeros_like(selected).scatter_(0, best_box, True)
    selected = torch.where(conflicts[None, :], winners, selected)

    # One-to-one runs this second ranking after conflicts are resolved.
    if final_k is not None:
        remaining_scores = scores * selected
        final_indices = remaining_scores.topk(min(final_k, num_points), dim=1).indices
        final_mask = torch.zeros_like(selected).scatter_(1, final_indices, True)
        selected = selected & final_mask

    return selected

def build_targets(gt_boxes, gt_labels, scores, pairwise_ciou, selected,
                  num_classes, eps=1e-9):
    """Return foreground [A], target boxes [A, 4], and class scores [A, C]."""
    num_points = scores.shape[1]
    foreground = selected.any(dim=0)
    target_boxes = gt_boxes.new_zeros((num_points, 4))
    target_scores = scores.new_zeros((num_points, num_classes))
    if scores.numel() == 0:
        return foreground, target_boxes, target_scores

    # Find the label and point for each final match.
    box_indices, point_indices = selected.nonzero(as_tuple=True)
    target_boxes[point_indices] = gt_boxes[box_indices]

    # Scale each match by the best alignment and overlap for its label.
    best_alignment = scores.masked_fill(~selected, 0.0).amax(dim=1)
    best_overlap = pairwise_ciou.clamp_min(0).masked_fill(~selected, 0.0).amax(dim=1)
    quality = (
        scores[box_indices, point_indices]
        * best_overlap[box_indices]
        / (best_alignment[box_indices] + eps)
    )
    target_scores[point_indices, gt_labels[box_indices]] = quality
    return foreground, target_boxes, target_scores

@torch.no_grad()
def assign_targets(points, predicted_boxes, class_logits, gt_boxes, gt_labels,
                   *, one_to_one=False):
    """Assign training targets for one image and one prediction branch.

    points: [A, 2] pixel centers; predicted_boxes: [A, 4] pixel XYXY.
    class_logits: [A, C] raw logits; gt_boxes: [G, 4] pixel XYXY.
    gt_labels: [G] integer class IDs. G can be zero.
    """
    candidates = candidate_mask(points, gt_boxes)
    overlaps = complete_iou(gt_boxes[:, None, :], predicted_boxes[None, :, :])
    scores = alignment_scores(class_logits, gt_labels, overlaps, candidates)
    selected = select_positives(
        scores, overlaps, candidates,
        top_k=7 if one_to_one else 10,
        final_k=1 if one_to_one else None,
    )
    return build_targets(
        gt_boxes, gt_labels, scores, overlaps, selected,
        num_classes=class_logits.shape[1],
    )
