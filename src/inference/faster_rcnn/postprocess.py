"""Decode RoI head outputs into final detections in original image coordinates."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.ops.anchors import BoxCoder
from src.ops.boxes import clip_boxes_to_image, usable_boxes


def scale_boxes_to_original(
    boxes: Tensor, resized_size: tuple[int, int], original_size: tuple[int, int],
) -> Tensor:
    """Map XYXY boxes from the resized image back to the original image."""
    resized_height, resized_width = resized_size
    original_height, original_width = original_size
    scale_x, scale_y = original_width / resized_width, original_height / resized_height
    return boxes * boxes.new_tensor((scale_x, scale_y, scale_x, scale_y))


class FasterRCNNPostProcessor:
    """Softmax scores, per-class box decoding, score filter and class-wise NMS per image.

    Uses Torchvision's batched NMS like the proposal stage.
    """

    def __init__(
        self,
        box_coder: BoxCoder,
        score_threshold: float = 0.05,
        nms_threshold: float = 0.5,
        max_detections: int = 100,
    ) -> None:
        """Set the RoI box coder, score filter, NMS IoU and per-image detection limit."""
        self.box_coder = box_coder
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_detections = max_detections

    @torch.no_grad()
    def __call__(
        self,
        class_logits: Tensor,
        box_deltas: Tensor,
        proposals: Sequence[Tensor],
        image_sizes: Sequence[tuple[int, int]],
        original_sizes: Sequence[tuple[int, int]] | None = None,
    ) -> list[dict[str, Tensor]]:
        """Return one {boxes, scores, labels} dict per image (labels are zero-based)."""
        from torchvision.ops import batched_nms

        counts = [len(boxes) for boxes in proposals]
        num_foreground = class_logits.shape[-1] - 1
        results = []
        for index, (boxes, scores, deltas, size) in enumerate(zip(
            proposals, class_logits.float().softmax(dim=-1).split(counts),
            box_deltas.split(counts), image_sizes,
        )):
            scores = scores[:, 1:].flatten()
            references = boxes[:, None, :].expand(-1, num_foreground, -1).reshape(-1, 4)
            candidates = self.box_coder.decode(deltas[:, 1:].reshape(-1, 4), references)
            labels = torch.arange(num_foreground, device=boxes.device).repeat(len(boxes))
            finite = torch.isfinite(candidates).all(dim=1)
            candidates = clip_boxes_to_image(candidates, size)
            valid = (scores > self.score_threshold) & finite & usable_boxes(candidates)
            candidates, scores, labels = candidates[valid], scores[valid], labels[valid]
            keep = batched_nms(candidates, scores, labels, self.nms_threshold)[: self.max_detections]
            candidates, scores, labels = candidates[keep], scores[keep], labels[keep]
            if original_sizes is not None:
                candidates = scale_boxes_to_original(candidates, size, original_sizes[index])
            results.append({"boxes": candidates, "scores": scores, "labels": labels})
        return results
