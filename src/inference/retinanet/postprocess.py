"""Decode RetinaNet anchor predictions and select detections for evaluation or inference."""

import torch


class RetinaNetPostProcessor:
    """Per level: threshold, keep top-k, decode and clip; then class-wise NMS per image."""

    level_names = ("p3", "p4", "p5", "p6", "p7")

    def __init__(
        self,
        box_coder,
        score_threshold=0.05,
        nms_threshold=0.5,
        pre_nms_topk=1000,
        max_detections=100,
        min_box_size=0.0,
    ):
        """Set the box coder, score filtering, NMS and detection limits."""
        self.box_coder = box_coder
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.pre_nms_topk = pre_nms_topk
        self.max_detections = max_detections
        self.min_box_size = min_box_size
        if not 0 <= self.score_threshold <= 1 or not 0 <= self.nms_threshold <= 1:
            raise ValueError("score_threshold and nms_threshold must be in [0, 1]")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (self.pre_nms_topk, self.max_detections)
        ):
            raise ValueError("pre_nms_topk and max_detections must be positive integers")
        if not self.min_box_size >= 0:
            raise ValueError("min_box_size must be nonnegative")

    @torch.no_grad()
    def __call__(self, predictions, anchors_per_level, image_sizes, original_sizes=None):
        """Return detections per image, optionally scaled to the original image size."""
        class_logits, box_deltas = predictions
        batch_size, _, _, _ = class_logits["p3"].shape
        if len(anchors_per_level) != len(self.level_names):
            raise ValueError("anchors_per_level must provide one tensor per level")
        if len(image_sizes) != batch_size or (
            original_sizes is not None and len(original_sizes) != batch_size
        ):
            raise ValueError("image sizes must match the prediction batch size")

        results = []
        for image_index, image_size in enumerate(image_sizes):
            per_level = [
                self._process_level(
                    class_logits[name][image_index],
                    box_deltas[name][image_index],
                    anchors,
                    image_size,
                )
                for name, anchors in zip(self.level_names, anchors_per_level)
            ]
            detections = self._merge_and_nms(per_level)
            if original_sizes is not None:
                detections["boxes"] = self._rescale_boxes(
                    detections["boxes"], image_size, original_sizes[image_index]
                )
            results.append(detections)
        return results

    def _process_level(self, logits, deltas, anchors, image_size):
        """Select one image level's candidates as flattened (anchor, class) scores."""
        _, height, width = logits.shape
        num_anchors = deltas.shape[0] // 4
        num_classes = logits.shape[0] // num_anchors
        if logits.shape[0] != num_anchors * num_classes or len(anchors) != height * width * num_anchors:
            raise ValueError("logits, deltas and anchors must describe the same anchor grid")

        # Same location-major, anchor-fastest order as AnchorGenerator.
        scores = (
            logits.view(num_anchors, num_classes, height, width)
            .permute(2, 3, 0, 1)
            .reshape(-1)
            .float()
            .sigmoid()
        )
        deltas = deltas.view(num_anchors, 4, height, width).permute(2, 3, 0, 1).reshape(-1, 4)

        # Each anchor can produce multiple class candidates; do not argmax.
        candidate_indices = (scores > self.score_threshold).nonzero(as_tuple=True)[0]
        scores = scores[candidate_indices]
        scores, order = scores.topk(min(self.pre_nms_topk, scores.numel()))
        candidate_indices = candidate_indices[order]
        anchor_indices = candidate_indices // num_classes
        labels = candidate_indices % num_classes

        image_height, image_width = image_size
        boxes = self.box_coder.decode(deltas[anchor_indices], anchors[anchor_indices])
        boxes[:, 0::2] = boxes[:, 0::2].clamp(min=0, max=image_width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(min=0, max=image_height)
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        # Boxes fully inside batch padding collapse to zero size after clipping.
        keep = (widths > 0) & (heights > 0)
        keep &= (widths >= self.min_box_size) & (heights >= self.min_box_size)
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    def _merge_and_nms(self, level_detections):
        """Merge all levels of one image, run class NMS and keep the top detections."""
        from torchvision.ops import batched_nms

        boxes = torch.cat([detections["boxes"] for detections in level_detections])
        scores = torch.cat([detections["scores"] for detections in level_detections])
        labels = torch.cat([detections["labels"] for detections in level_detections])

        # Use Torchvision's C++/CUDA batched_nms (matching Faster R-CNN) for fair GPU latency;
        # the pure-PyTorch reference implementation remains in src.ops.boxes.
        keep = batched_nms(boxes.float(), scores.float(), labels, self.nms_threshold)[
            : self.max_detections
        ]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    @staticmethod
    def _rescale_boxes(boxes, image_size, original_size):
        """Return boxes rescaled from resized image coordinates to original ones."""
        image_height, image_width = image_size
        original_height, original_width = original_size
        scale = boxes.new_tensor(
            [
                original_width / image_width,
                original_height / image_height,
                original_width / image_width,
                original_height / image_height,
            ]
        )
        return boxes * scale
