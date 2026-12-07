"""Anchor boxes and anchor-relative box encoding for anchor-based detectors."""

import math

import torch


def octave_anchor_sizes(base_sizes=(32, 64, 128, 256, 512), scales_per_octave=3):
    """Return per-level sizes base * 2^(i / scales_per_octave), truncated to int.

    The defaults give the RetinaNet sizes (32, 40, 50), (64, 80, 101), ... on P3-P7.
    Truncation follows the common Torchvision/Detectron recipe.
    """
    if isinstance(scales_per_octave, bool) or not isinstance(scales_per_octave, int):
        raise ValueError("scales_per_octave must be a positive integer")
    if scales_per_octave <= 0 or not base_sizes or any(size <= 0 for size in base_sizes):
        raise ValueError("base_sizes must be positive and scales_per_octave must be positive")
    return tuple(
        tuple(int(base * 2 ** (index / scales_per_octave)) for index in range(scales_per_octave))
        for base in base_sizes
    )


def cell_anchors(sizes, aspect_ratios, device=None):
    """Return [A, 4] zero-centered XYXY anchors, ratio-major with sizes changing fastest.

    aspect_ratio is height / width; every anchor keeps the area size * size.
    """
    sizes = torch.as_tensor(sizes, dtype=torch.float32, device=device)
    ratios = torch.as_tensor(aspect_ratios, dtype=torch.float32, device=device)
    if sizes.ndim != 1 or ratios.ndim != 1 or not len(sizes) or not len(ratios):
        raise ValueError("sizes and aspect_ratios must be non-empty 1-D sequences")
    if (sizes <= 0).any() or (ratios <= 0).any():
        raise ValueError("sizes and aspect_ratios must be positive")
    height_ratios = ratios.sqrt()
    width_ratios = 1 / height_ratios
    widths = (width_ratios[:, None] * sizes[None, :]).reshape(-1)
    heights = (height_ratios[:, None] * sizes[None, :]).reshape(-1)

    # Round to whole pixels as in the reference RetinaNet implementations.
    return (torch.stack((-widths, -heights, widths, heights), dim=1) / 2).round()


def grid_anchors(height, width, stride, base_anchors):
    """Return [H*W*A, 4] anchors in row order, with anchors changing fastest per cell.

    Cell offsets start at 0 (top-left of each stride cell), matching Torchvision.
    """
    device = base_anchors.device
    shifts_x = torch.arange(width, dtype=torch.float32, device=device) * stride
    shifts_y = torch.arange(height, dtype=torch.float32, device=device) * stride
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    shift_x, shift_y = shift_x.reshape(-1), shift_y.reshape(-1)
    shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=1)
    return (shifts[:, None, :] + base_anchors[None, :, :]).reshape(-1, 4)


class AnchorGenerator:
    """Generate anchors for P3-P7 feature maps of one padded batch."""

    def __init__(
        self,
        sizes=None,
        aspect_ratios=(0.5, 1.0, 2.0),
        strides=(8, 16, 32, 64, 128),
    ):
        """Set per-level anchor sizes, shared aspect ratios and feature strides."""
        self.sizes = tuple(tuple(level) for level in (sizes or octave_anchor_sizes()))
        self.aspect_ratios = tuple(float(ratio) for ratio in aspect_ratios)
        self.strides = tuple(int(stride) for stride in strides)
        if len(self.sizes) != len(self.strides):
            raise ValueError("anchor sizes must provide one entry per feature stride")
        counts = {len(level) * len(self.aspect_ratios) for level in self.sizes}
        if len(counts) != 1:
            raise ValueError("every level must have the same number of anchors")
        self.num_anchors_per_location = counts.pop()
        # Validate sizes/ratios once on CPU.
        for level in self.sizes:
            cell_anchors(level, self.aspect_ratios)

    def __call__(self, feature_shapes, device=None):
        """Return a list with one [H*W*A, 4] tensor per (height, width) feature shape."""
        if len(feature_shapes) != len(self.strides):
            raise ValueError("feature_shapes must match the number of anchor levels")
        return [
            grid_anchors(height, width, stride, cell_anchors(sizes, self.aspect_ratios, device))
            for (height, width), stride, sizes in zip(feature_shapes, self.strides, self.sizes)
        ]


class BoxCoder:
    """Encode boxes as (dx, dy, dw, dh) offsets relative to anchors and decode them back."""

    def __init__(self, weights=(1.0, 1.0, 1.0, 1.0), scale_clamp=math.log(1000.0 / 16)):
        """Set per-coordinate weights and the maximum log-scale used when decoding."""
        if len(weights) != 4 or any(weight <= 0 for weight in weights):
            raise ValueError("weights must contain four positive values")
        self.weights = tuple(float(weight) for weight in weights)
        self.scale_clamp = float(scale_clamp)

    def encode(self, boxes, anchors):
        """Return [N, 4] regression targets for matched XYXY boxes and anchors."""
        boxes, anchors = boxes.float(), anchors.float()
        wx, wy, ww, wh = self.weights
        anchor_widths = anchors[:, 2] - anchors[:, 0]
        anchor_heights = anchors[:, 3] - anchors[:, 1]
        anchor_x = anchors[:, 0] + 0.5 * anchor_widths
        anchor_y = anchors[:, 1] + 0.5 * anchor_heights

        box_widths = boxes[:, 2] - boxes[:, 0]
        box_heights = boxes[:, 3] - boxes[:, 1]
        box_x = boxes[:, 0] + 0.5 * box_widths
        box_y = boxes[:, 1] + 0.5 * box_heights

        return torch.stack(
            (
                wx * (box_x - anchor_x) / anchor_widths,
                wy * (box_y - anchor_y) / anchor_heights,
                ww * torch.log(box_widths / anchor_widths),
                wh * torch.log(box_heights / anchor_heights),
            ),
            dim=1,
        )

    def decode(self, deltas, anchors):
        """Return [N, 4] XYXY boxes from regression deltas and their anchors."""
        deltas, anchors = deltas.float(), anchors.float()
        wx, wy, ww, wh = self.weights
        widths = anchors[:, 2] - anchors[:, 0]
        heights = anchors[:, 3] - anchors[:, 1]
        center_x = anchors[:, 0] + 0.5 * widths
        center_y = anchors[:, 1] + 0.5 * heights

        dx, dy = deltas[:, 0] / wx, deltas[:, 1] / wy
        # Clamp log-scales so exp() cannot overflow early in training.
        dw = (deltas[:, 2] / ww).clamp(max=self.scale_clamp)
        dh = (deltas[:, 3] / wh).clamp(max=self.scale_clamp)

        pred_x = dx * widths + center_x
        pred_y = dy * heights + center_y
        half_w = 0.5 * torch.exp(dw) * widths
        half_h = 0.5 * torch.exp(dh) * heights
        return torch.stack((pred_x - half_w, pred_y - half_h, pred_x + half_w, pred_y + half_h), dim=1)
