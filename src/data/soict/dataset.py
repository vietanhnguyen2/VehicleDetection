"""Read SOICT Hackathon 2024 Roboflow COCO exports into canonical detection samples.

Expected directory layout (Roboflow COCO export):
    <root>/
      train/
        _annotations.coco.json
        *.jpg
      valid/   (or val/)
        _annotations.coco.json
        *.jpg
      test/    (optional)
        _annotations.coco.json
        *.jpg

Also handles a single extra nesting directory (common when uploading a zipped
folder as a Kaggle Dataset).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.data.contracts import TargetDict
from src.data.transform import Compose, ToTensor

DEFAULT_SOICT_CLASS_NAMES: tuple[str, ...] = ("car", "motorbike", "tourist bus", "truck")
_SPLIT_DIR_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "val": ("valid", "val"),
    "valid": ("valid", "val"),
    "test": ("test",),
}
_CAM_FRAME_RE = re.compile(r"^(?P<cam>[A-Za-z]+_\d+)_(?P<frame>\d+)")


@dataclass(frozen=True)
class _CocoSample:
    """In-memory index entry for one annotated COCO image."""

    image_id: int
    file_name: str
    image_path: Path
    width: int
    height: int
    video_id: str
    frame_num: int
    boxes_xywh: np.ndarray  # [N, 4] float64 in original pixel coordinates
    labels: np.ndarray  # [N] int64 in 0..C-1


def _has_split_coco(directory: Path, split: str) -> bool:
    for folder_name in _SPLIT_DIR_ALIASES[split]:
        split_dir = directory / folder_name
        if split_dir.is_dir() and (split_dir / "_annotations.coco.json").is_file():
            return True
    return False


def resolve_soict_root(root: str | Path) -> Path:
    """Resolve the SOICT COCO root directory, unwrapping one nested folder if present."""
    candidate = Path(root).expanduser()
    if _has_split_coco(candidate, "train"):
        return candidate
    if candidate.is_dir():
        nested = [
            child
            for child in sorted(candidate.iterdir())
            if child.is_dir() and _has_split_coco(child, "train")
        ]
        if len(nested) == 1:
            return nested[0]
    raise FileNotFoundError(
        f"Could not find SOICT COCO layout under {candidate}. "
        "Expected <root>/train/_annotations.coco.json (and valid/_annotations.coco.json)."
    )


def _resolve_split_dir(root: Path, split: str) -> Path:
    key = split.strip().lower()
    if key not in _SPLIT_DIR_ALIASES:
        raise ValueError("split must be one of 'train', 'val', 'valid', or 'test'")
    for folder_name in _SPLIT_DIR_ALIASES[key]:
        split_dir = root / folder_name
        if split_dir.is_dir() and (split_dir / "_annotations.coco.json").is_file():
            return split_dir
    aliases = "/".join(_SPLIT_DIR_ALIASES[key])
    raise FileNotFoundError(f"Missing SOICT split '{aliases}' with _annotations.coco.json under {root}")


def _parse_camera_and_frame(file_name: str, fallback_index: int) -> tuple[str, int]:
    """Extract camera ID and frame number from Roboflow filenames like cam_01_00785_jpg.rf.*.jpg."""
    stem = Path(file_name).name
    match = _CAM_FRAME_RE.match(stem)
    if match:
        return match.group("cam"), int(match.group("frame"))
    prefix = stem.split("_", 1)[0] or "soict"
    return prefix, fallback_index


def _clip_xywh_to_xyxy(boxes_xywh: np.ndarray, height: int, width: int) -> tuple[Tensor, Tensor]:
    """Convert [N, 4] xywh boxes to clipped xyxy float32 tensor and valid boolean mask."""
    if boxes_xywh.size == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.bool),
        )
    x1 = np.clip(boxes_xywh[:, 0], 0.0, float(width))
    y1 = np.clip(boxes_xywh[:, 1], 0.0, float(height))
    x2 = np.clip(boxes_xywh[:, 0] + boxes_xywh[:, 2], 0.0, float(width))
    y2 = np.clip(boxes_xywh[:, 1] + boxes_xywh[:, 3], 0.0, float(height))
    valid = (x2 > x1) & (y2 > y1)
    xyxy = np.stack([x1, y1, x2, y2], axis=1)[valid]
    return (
        torch.as_tensor(xyxy, dtype=torch.float32),
        torch.as_tensor(valid, dtype=torch.bool),
    )


class SOICTDataset(Dataset[tuple[Tensor, TargetDict]]):
    """SOICT Hackathon 2024 traffic vehicle detection dataset in Roboflow COCO format."""

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        class_names: Sequence[str] = DEFAULT_SOICT_CLASS_NAMES,
        stride: int = 1,
        transforms: Compose | None = None,
    ) -> None:
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            raise ValueError("stride must be a positive integer")

        self.class_names = tuple(str(name) for name in class_names)
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must contain unique, non-empty class names")

        self.root = resolve_soict_root(root)
        self.split = split.strip().lower()
        self.split_dir = _resolve_split_dir(self.root, self.split)
        self.annotation_path = self.split_dir / "_annotations.coco.json"
        self.stride = stride
        self.transforms = transforms

        payload = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        categories = payload.get("categories", [])
        images = payload.get("images", [])
        annotations = payload.get("annotations", [])

        # Match COCO category names (case-insensitive) to contiguous 0-based class IDs.
        # Roboflow exports include an unused parent supercategory (e.g. id=0 "vehicles"),
        # which is ignored unless an annotation actually references it.
        name_to_label = {name.strip().lower(): idx for idx, name in enumerate(self.class_names)}
        cat_id_to_label: dict[int, int] = {}
        cat_id_to_name: dict[int, str] = {}
        for cat in categories:
            cat_id = int(cat["id"])
            cat_name = str(cat["name"]).strip()
            cat_id_to_name[cat_id] = cat_name
            lowered = cat_name.lower()
            if lowered in name_to_label:
                cat_id_to_label[cat_id] = name_to_label[lowered]

        missing_classes = [
            name for name in self.class_names if name.strip().lower() not in {n.lower() for n in cat_id_to_name.values()}
        ]
        if missing_classes:
            raise ValueError(
                f"Requested class_names {missing_classes} not found in {self.annotation_path} "
                f"(available categories: {sorted(cat_id_to_name.values())})"
            )

        anns_by_image: dict[int, list[tuple[list[float], int]]] = defaultdict(list)
        for ann in annotations:
            cat_id = int(ann["category_id"])
            if cat_id not in cat_id_to_label:
                cat_name = cat_id_to_name.get(cat_id, "<unknown>")
                raise ValueError(
                    f"Annotation in {self.annotation_path} references unmapped category_id={cat_id} "
                    f"({cat_name!r}); expected one of {list(self.class_names)}"
                )
            bbox = ann["bbox"]
            if len(bbox) != 4:
                raise ValueError(f"Expected 4-value COCO bbox in {self.annotation_path}, got {bbox!r}")
            anns_by_image[int(ann["image_id"])].append(
                ([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])], cat_id_to_label[cat_id])
            )

        sorted_images = sorted(images, key=lambda item: (str(item["file_name"]), int(item["id"])))
        self._samples: list[_CocoSample] = []
        for idx, image_info in enumerate(sorted_images):
            if idx % stride != 0:
                continue
            file_name = str(image_info["file_name"])
            image_path = self.split_dir / file_name
            if not image_path.is_file():
                raise FileNotFoundError(f"COCO image listed in {self.annotation_path} not found: {image_path}")
            raw_image_id = int(image_info["id"])
            img_anns = anns_by_image.get(raw_image_id, [])
            if img_anns:
                boxes_xywh = np.asarray([item[0] for item in img_anns], dtype=np.float64)
                labels = np.asarray([item[1] for item in img_anns], dtype=np.int64)
            else:
                boxes_xywh = np.zeros((0, 4), dtype=np.float64)
                labels = np.zeros((0,), dtype=np.int64)

            video_id, frame_num = _parse_camera_and_frame(file_name, fallback_index=idx + 1)
            self._samples.append(
                _CocoSample(
                    image_id=len(self._samples) + 1,
                    file_name=file_name,
                    image_path=image_path,
                    width=int(image_info["width"]),
                    height=int(image_info["height"]),
                    video_id=video_id,
                    frame_num=frame_num,
                    boxes_xywh=boxes_xywh,
                    labels=labels,
                )
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[Tensor, TargetDict]:
        sample = self._samples[index]
        with Image.open(sample.image_path) as source:
            image = ToTensor()(source)
        height, width = int(image.shape[1]), int(image.shape[2])

        boxes, keep = _clip_xywh_to_xyxy(sample.boxes_xywh, height, width)
        labels = torch.as_tensor(sample.labels, dtype=torch.int64)[keep]
        boxes_xywh_orig = torch.as_tensor(sample.boxes_xywh, dtype=torch.float32)[keep]

        target: TargetDict = {
            "boxes": boxes,
            "boxes_xywh_original": boxes_xywh_orig,
            "labels": labels,
            "image_id": sample.image_id,
            "original_size": (height, width),
            "video_id": sample.video_id,
            "frame_num": sample.frame_num,
            "image_path": str(sample.image_path),
            "file_name": sample.file_name,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
