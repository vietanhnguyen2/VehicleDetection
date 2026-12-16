"""Decode FCOS predictions and select detections for evaluation or inference."""

import torch

from src.ops.points import generate_points


def decode_ltrb(points, distances):
    """Convert point centers and pixel l/t/r/b distances to XYXY boxes."""
    return torch.stack(
        (
            points[:, 0] - distances[:, 0],
            points[:, 1] - distances[:, 1],
            points[:, 0] + distances[:, 2],
            points[:, 1] + distances[:, 3],
        ),
        dim=-1,
    )


class FCOSPostProcessor:
    """Decode P3-P7, filter candidates and apply NMS; return zero-based class IDs."""

    level_names = ("p3", "p4", "p5", "p6", "p7")
    strides = (8, 16, 32, 64, 128)

    def __init__(
        self,
        score_threshold=0.05,
        nms_threshold=0.6,
        pre_nms_topk=1000,
        max_detections=100,
        min_box_size=0.0,
        *,
        level_names=("p3", "p4", "p5", "p6", "p7"),
        strides=(8, 16, 32, 64, 128),
    ):
        """Set score filtering, NMS, pyramid geometry and detection limits."""
        # Settings come from the experiment configuration.
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.pre_nms_topk = pre_nms_topk
        self.max_detections = max_detections
        self.min_box_size = min_box_size
        if not level_names or len(level_names) != len(strides):
            raise ValueError("level_names and strides must be non-empty and match in length")
        self.level_names = tuple(level_names)
        self.strides = tuple(strides)
        if not 0 <= self.score_threshold <= 1 or not 0 <= self.nms_threshold <= 1:
            raise ValueError("score_threshold and nms_threshold must be in [0, 1]")
        if any(
            not isinstance(value, int) or value <= 0
            for value in (self.pre_nms_topk, self.max_detections)
        ):
            raise ValueError("pre_nms_topk and max_detections must be positive integers")
        if not self.min_box_size >= 0:
            raise ValueError("min_box_size must be nonnegative")

    @torch.no_grad()
    def __call__(self, predictions, image_sizes, original_sizes=None):
        """Return detections per image, optionally scaled to the original size."""
        batch_size = self._validate_inputs(predictions, image_sizes, original_sizes)
        per_image = [[] for _ in range(batch_size)]

        # Process one FPN level at a time, collecting its detections per image.
        for name, stride in zip(self.level_names, self.strides):
            level_data = self._prepare_level(predictions, name, stride)
            for image_index, image_size in enumerate(image_sizes):
                detections = self._process_level_for_image(level_data, image_index, image_size)
                per_image[image_index].append(detections)

        results = []
        for image_index, level_detections in enumerate(per_image):
            detections = self._merge_and_nms(level_detections)
            if original_sizes is not None:
                detections["boxes"] = self._rescale_boxes(
                    detections["boxes"], image_sizes[image_index], original_sizes[image_index]
                )
            results.append(detections)
        return results

    def _validate_inputs(self, predictions, image_sizes, original_sizes):
        """Check batch sizes, image extents and every level's shapes/device."""
        classification, regression, centerness = predictions
        first = classification[self.level_names[0]]
        if first.ndim != 4 or first.shape[1] < 1:
            raise ValueError("classification must have shape [B, C, H, W] with C > 0")
        batch_size, num_classes = first.shape[:2]
        device = first.device
        if len(image_sizes) != batch_size:
            raise ValueError("image_sizes must match the prediction batch size")
        if original_sizes is not None and len(original_sizes) != batch_size:
            raise ValueError("original_sizes must match the prediction batch size")
        sizes_to_check = list(image_sizes) + (
            [] if original_sizes is None else list(original_sizes)
        )
        if any(height <= 0 or width <= 0 for height, width in sizes_to_check):
            raise ValueError("image sizes must contain positive (height, width) pairs")

        for name in self.level_names:
            cls, box, ctr = classification[name], regression[name], centerness[name]
            if cls.ndim != 4 or cls.shape[:2] != (batch_size, num_classes):
                raise ValueError("classification levels must share batch size and class count")
            height, width = cls.shape[-2:]
            if box.shape != (batch_size, 4, height, width) or ctr.shape != (
                batch_size,
                1,
                height,
                width,
            ):
                raise ValueError(
                    "regression and centerness must match classification spatial sizes"
                )
            if any(tensor.device != device for tensor in (cls, box, ctr)):
                raise ValueError("all prediction tensors must be on the same device")
        return batch_size

    def _prepare_level(self, predictions, name, stride):
        """Build point grids, pixel distances and combined class/centerness scores."""
        classification, regression, centerness = predictions
        cls, box, ctr = classification[name], regression[name], centerness[name]
        batch_size, num_classes, height, width = cls.shape

        # Preserve the row/column order used by TargetAssigner's grid points.
        points = generate_points(height, width, stride, device=cls.device)
        class_probability = (
            cls.permute(0, 2, 3, 1).reshape(batch_size, -1, num_classes).float().sigmoid()
        )
        center_probability = ctr.reshape(batch_size, -1).float().sigmoid()
        distances = box.permute(0, 2, 3, 1).reshape(batch_size, -1, 4).float()
        scores = torch.sqrt(class_probability * center_probability[:, :, None])
        return {"points": points, "scores": scores, "distances": distances}

    def _process_level_for_image(self, level_data, image_index, image_size):
        """Filter padding, select top candidates, decode and clip one image level."""
        points = level_data["points"]
        scores = level_data["scores"][image_index]
        distances = level_data["distances"][image_index]
        image_height, image_width = image_size

        # Reject padding and invalid distances before selecting class candidates.
        valid_points = (points[:, 0] < image_width) & (points[:, 1] < image_height)
        valid_points &= torch.isfinite(distances).all(dim=-1)
        valid_points &= (distances >= 0).all(dim=-1)
        candidates = (scores > self.score_threshold) & valid_points[:, None]

        # Each point can produce multiple class candidates; do not argmax.
        point_indices, class_indices = candidates.nonzero(as_tuple=True)
        scores = scores[point_indices, class_indices]
        scores, order = scores.topk(min(self.pre_nms_topk, scores.numel()))
        point_indices = point_indices[order]
        labels = class_indices[order]

        # These tensor operations also handle zero candidates without a special
        # return value, keeping the same dictionary structure for every level.
        boxes = decode_ltrb(points[point_indices], distances[point_indices])
        boxes[:, 0::2].clamp_(min=0, max=image_width)
        boxes[:, 1::2].clamp_(min=0, max=image_height)
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        keep = (widths > 0) & (heights > 0)
        keep &= (widths >= self.min_box_size) & (heights >= self.min_box_size)
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    def _merge_and_nms(self, level_detections):
        """Merge all levels of ONE image, run class NMS and keep top detections."""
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
