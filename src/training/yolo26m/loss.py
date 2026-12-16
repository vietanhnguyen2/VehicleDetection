import torch
import torch.nn.functional as F

from src.models.yolo26m.geometry import complete_iou, decode_boxes, make_points
from src.ops.losses import nwd_loss_xyxy
from src.training.yolo26m.target_assignment import assign_targets


def classification_loss(class_logits, target_scores):
    """Compute BCE over all points and classes in one prediction branch.

    Both tensors have shape [B, A, C]: batch, points, classes.
    Pass raw logits, not sigmoid probabilities.
    """
    target_scores = target_scores.float()
    normalizer = target_scores.sum().clamp_min(1.0)
    loss_sum = F.binary_cross_entropy_with_logits(
        class_logits.float(), target_scores, reduction="sum",
    )
    return loss_sum / normalizer

def box_overlap_loss(
    predicted_boxes, target_boxes, target_scores, foreground,
    *, nwd_weight=0.0, nwd_constant=12.8,
):
    """Compute weighted CIoU (or hybrid CIoU + NWD) loss for matched points only.

    Boxes: [B, A, 4] in XYXY pixels. Scores: [B, A, C].
    Foreground: [B, A] boolean mask from target assignment.
    """
    if not 0.0 <= nwd_weight <= 1.0:
        raise ValueError("nwd_weight must be between 0 and 1")
    point_weights = target_scores.float().sum(dim=-1)
    normalizer = point_weights.sum().clamp_min(1.0)

    predicted = predicted_boxes[foreground]
    expected = target_boxes[foreground]
    ciou_loss = 1.0 - complete_iou(predicted, expected)
    if nwd_weight > 0.0:
        nwd = nwd_loss_xyxy(predicted, expected, constant=nwd_constant)
        box_err = (1.0 - float(nwd_weight)) * ciou_loss + float(nwd_weight) * nwd
    else:
        box_err = ciou_loss
    return (box_err * point_weights[foreground]).sum() / normalizer

def distance_loss(raw_boxes, points, point_strides, target_boxes,
                  target_scores, foreground, image_size):
    """Compute weighted L1 error on matched left/top/right/bottom distances.

    raw_boxes: [B, 4, A] in grid cells. Points [A, 2] and target boxes
    [B, A, 4] are in pixels. image_size is the padded (height, width).
    """
    height, width = image_size
    predicted = raw_boxes.transpose(1, 2).float()[foreground]
    point_indices = foreground.nonzero(as_tuple=True)[1]
    centers = points[point_indices].float()
    predicted_pixels = predicted * point_strides[point_indices].float()

    boxes = target_boxes[foreground].float()
    target_pixels = torch.cat((centers - boxes[:, :2], boxes[:, 2:] - centers), dim=-1)
    scale = predicted_pixels.new_tensor([width, height, width, height])
    errors = ((predicted_pixels - target_pixels).abs() / scale).mean(dim=-1)

    point_weights = target_scores.float().sum(dim=-1)
    normalizer = point_weights.sum().clamp_min(1.0)
    return (errors * point_weights[foreground]).sum() / normalizer

def branch_losses(
    prediction, targets, image_size, *, one_to_one, nwd_weight=0.0, nwd_constant=12.8,
):
    """Build targets and return the three loss terms for one branch."""
    raw_boxes = prediction["boxes"]
    class_logits = prediction["scores"].transpose(1, 2)
    points, point_strides = make_points(prediction["feats"])
    decoded_boxes = decode_boxes(raw_boxes, points, point_strides)

    assignments = [
        assign_targets(
            points, decoded_boxes[index], class_logits[index],
            target["boxes"], target["labels"], one_to_one=one_to_one,
        )
        for index, target in enumerate(targets)
    ]
    foreground, target_boxes, target_scores = (
        torch.stack(parts) for parts in zip(*assignments)
    )
    return {
        "classification": classification_loss(class_logits, target_scores),
        "box": box_overlap_loss(
            decoded_boxes, target_boxes, target_scores, foreground,
            nwd_weight=nwd_weight, nwd_constant=nwd_constant,
        ),
        "distance": distance_loss(
            raw_boxes, points, point_strides, target_boxes,
            target_scores, foreground, image_size,
        ),
    }


def yolo26m_loss(outputs, targets, image_size, *, box_gain, cls_gain,
                 distance_gain, one_to_many_weight=0.8,
                 nwd_weight=0.0, nwd_constant=12.8):
    """Combine both branches and return the scalar loss plus its parts."""
    parts = {
        "one2many": branch_losses(
            outputs["one2many"], targets, image_size, one_to_one=False,
            nwd_weight=nwd_weight, nwd_constant=nwd_constant,
        ),
        "one2one": branch_losses(
            outputs["one2one"], targets, image_size, one_to_one=True,
            nwd_weight=nwd_weight, nwd_constant=nwd_constant,
        ),
    }

    def weighted_sum(terms):
        return (
            box_gain * terms["box"]
            + cls_gain * terms["classification"]
            + distance_gain * terms["distance"]
        )

    total = (
        one_to_many_weight * weighted_sum(parts["one2many"])
        + (1.0 - one_to_many_weight) * weighted_sum(parts["one2one"])
    )
    return total, parts
