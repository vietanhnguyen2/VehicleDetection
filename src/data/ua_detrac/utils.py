"""Helpers for reading XML labels, clipping boxes and measuring occlusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from xml.etree import ElementTree as ET

import numpy as np
import torch
from torch import Tensor


def dataset_subdir(root: Path, name: str) -> Path:
    """Resolve a flat lab directory or its same-named Kaggle subdirectory."""
    directory = root / name
    nested = directory / name
    return nested if nested.is_dir() else directory


def _read_box(node: ET.Element | None, context: str) -> list[float]:
    """Read and check an XML box: [left, top, width, height] in pixels."""
    if node is None:
        raise ValueError(f"Missing box in {context}")

    box = [float(node.attrib[key]) for key in ("left", "top", "width", "height")]
    if not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
        raise ValueError(f"Invalid box geometry in {context}: {box}")

    return box


def _occlusion_metadata(box: Sequence[float], overlaps: Sequence[dict]) -> tuple[float, str]:
    """Return the hidden fraction of the original box and what hides it.

    Count pixels covered by status 0 (vehicle) or -1 (background), before clipping
    the box to the image. Status 1 means this vehicle hides another vehicle.
    """
    left, top, width, height = box
    hidden = [region for region in overlaps if region["occlusion_status"] in {0, -1}]
    if not hidden:
        return 0.0, "none"

    # Count each hidden pixel once, even where regions overlap.
    cols, rows = int(np.ceil(width)), int(np.ceil(height))
    mask = np.zeros((rows, cols), dtype=bool)
    sources: set[str] = set()

    for region in hidden:
        r_left, r_top, r_width, r_height = region["bbox_xywh"]

        x0 = max(0, int(np.floor(r_left - left)))
        y0 = max(0, int(np.floor(r_top - top)))
        x1 = min(cols, int(np.ceil(r_left + r_width - left)))
        y1 = min(rows, int(np.ceil(r_top + r_height - top)))

        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
            sources.add("vehicle" if region["occlusion_status"] == 0 else "background")

    if len(sources) == 1:
        source = next(iter(sources))
    elif sources:
        source = "both"
    else:
        source = "none"

    return float(mask.mean()), source


def _clip_xywh(boxes_xywh: np.ndarray, height: int, width: int) -> tuple[Tensor, Tensor]:
    """Convert XYWH to XYXY, clip to the image and return valid boxes with a keep mask."""
    boxes = torch.tensor(boxes_xywh, dtype=torch.float32)
    boxes[:, 2:] += boxes[:, :2]

    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)

    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep], keep


@dataclass(frozen=True, slots=True)
class _FrameAnnotation:
    """Store one frame's XML boxes, labels and matching metadata."""

    video_id: str
    frame_num: int
    boxes_xywh: np.ndarray
    labels: np.ndarray
    density: int
    metadata: dict[str, np.ndarray]
    occlusions: list[list[dict]]
    occlusion_source: list[str]


def _read_frame(
    frame: ET.Element,
    video: str,
    path: Path,
    class_to_id: dict[str, int],
) -> _FrameAnnotation:
    """Read all vehicle boxes, labels and metadata from one XML frame."""
    number = int(frame.attrib["num"])
    if number <= 0:
        raise ValueError(f"Invalid frame number in {path}: {number}")

    boxes = []
    labels = []
    tracks = []
    truncation = []
    orientation = []
    speed = []
    trajectory = []
    all_overlaps = []
    ratios = []
    sources = []

    # Keep boxes, labels and metadata in the same vehicle order.
    for obj in frame.findall("target_list/target"):
        attributes = obj.find("attribute")
        if attributes is None:
            raise ValueError(f"Missing target attribute in {path}, frame {number}")

        label = attributes.attrib["vehicle_type"]
        if label not in class_to_id:
            raise ValueError(f"{path.name}, frame {number}: unknown vehicle_type {label!r}")

        box = _read_box(obj.find("box"), f"{path.name}, frame {number}")
        overlaps = [
            {
                "bbox_xywh": _read_box(region, f"{path.name}, frame {number} occlusion"),
                "occlusion_id": int(region.attrib["occlusion_id"]),
                "occlusion_status": int(region.attrib["occlusion_status"]),
            }
            for region in obj.findall("occlusion/region_overlap")
        ]
        ratio, source = _occlusion_metadata(box, overlaps)

        boxes.append(box)
        labels.append(class_to_id[label])
        tracks.append(int(obj.attrib["id"]))
        truncation.append(float(attributes.attrib["truncation_ratio"]))
        orientation.append(float(attributes.attrib["orientation"]))
        speed.append(float(attributes.attrib["speed"]))
        trajectory.append(int(float(attributes.attrib["trajectory_length"])))
        all_overlaps.append(overlaps)
        ratios.append(ratio)
        sources.append(source)

    if len(set(tracks)) != len(tracks):
        raise ValueError(f"Duplicate target ID in {path}, frame {number}")

    return _FrameAnnotation(
        video_id=video,
        frame_num=number,
        boxes_xywh=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        labels=np.asarray(labels, dtype=np.int64),
        density=int(frame.attrib["density"]),
        metadata={
            "track_ids": np.asarray(tracks, dtype=np.int64),
            "truncation_ratio": np.asarray(truncation, dtype=np.float32),
            "orientation": np.asarray(orientation, dtype=np.float32),
            "speed": np.asarray(speed, dtype=np.float32),
            "trajectory_length": np.asarray(trajectory, dtype=np.int64),
            "occlusion_ratio": np.asarray(ratios, dtype=np.float32),
        },
        occlusions=all_overlaps,
        occlusion_source=sources,
    )
