"""Point grids and box geometry reused by FCOS assignment and decoding."""

import torch


def generate_points(height, width, stride, device=None):
    """Return [H*W, 2] pixel centers in row order, with x changing fastest."""
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * stride
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)


def compute_ltrb(points, boxes):
    """Return [P, G, 4] l/t/r/b distances from points to XYXY boxes."""
    x, y = points[:, 0, None], points[:, 1, None]
    return torch.stack(
        (
            x - boxes[None, :, 0],
            y - boxes[None, :, 1],
            boxes[None, :, 2] - x,
            boxes[None, :, 3] - y,
        ),
        dim=-1,
    )


def compute_centerness(ltrb):
    """Compute [...] centerness from positive [..., 4] (l, t, r, b) targets."""
    lr = ltrb[..., (0, 2)]
    tb = ltrb[..., (1, 3)]
    return (
        (lr.min(dim=-1).values / lr.max(dim=-1).values)
        * (tb.min(dim=-1).values / tb.max(dim=-1).values)
    ).sqrt()
