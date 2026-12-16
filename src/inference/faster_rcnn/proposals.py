"""Turn RPN outputs into proposals for the RoI head (used in training and inference)."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from src.ops.anchors import BoxCoder
from src.ops.boxes import clip_boxes_to_image, usable_boxes

# (logits [A], deltas [A, 4], anchors [A, 4], valid [A]) for one image and pyramid level.
RPNLevel = tuple[Tensor, Tensor, Tensor, Tensor]


class ProposalGenerator:
    """Per level keep the top-k anchors, decode and clip; then NMS across levels.

    k (and the number of proposals kept after NMS) is 2000 in training and 1000 in
    inference. Uses Torchvision's batched NMS: the RPN runs NMS on thousands of boxes
    per image every step, which the pure-PyTorch NMS in `src.ops` is too slow for.
    """

    def __init__(
        self,
        box_coder: BoxCoder,
        *,
        train_topk: int = 2000,
        test_topk: int = 1000,
        nms_threshold: float = 0.7,
        min_size: float = 1.0,
    ) -> None:
        """Set the RPN box coder, top-k for training/inference, NMS IoU and minimum box side."""
        self.box_coder = box_coder
        self.train_topk = train_topk
        self.test_topk = test_topk
        self.nms_threshold = nms_threshold
        self.min_size = min_size

    @torch.no_grad()
    def __call__(
        self, levels: Sequence[RPNLevel], image_size: tuple[int, int], *, training: bool,
    ) -> Tensor:
        """Return [K, 4] proposals for one image in the resized image coordinates."""
        from torchvision.ops import batched_nms

        limit = self.train_topk if training else self.test_topk
        boxes_all, scores_all, levels_all = [], [], []
        for level, (logits, deltas, anchors, valid) in enumerate(levels):
            indices = torch.where(valid)[0]
            top = logits[indices].float().topk(min(limit, len(indices))).indices
            indices = indices[top]
            boxes = self.box_coder.decode(deltas[indices], anchors[indices])
            scores = logits[indices].float().sigmoid()
            finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores)
            boxes = clip_boxes_to_image(boxes, image_size)
            keep = finite & usable_boxes(boxes, min_size=self.min_size)
            boxes_all.append(boxes[keep])
            scores_all.append(scores[keep])
            levels_all.append(torch.full_like(indices[keep], level))
        boxes, scores, ids = map(torch.cat, (boxes_all, scores_all, levels_all))
        return boxes[batched_nms(boxes, scores, ids, self.nms_threshold)[:limit]]
