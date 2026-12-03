"""Read UA-DETRAC images and labels using the layout in DATASET_STRUCTURE_VI.md.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence
from xml.etree import ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.config.model import DEFAULT_CLASS_NAMES
from src.data.contracts import TargetDict
from src.data.transform import Compose, ToTensor
from src.data.ua_detrac.utils import _clip_xywh, _FrameAnnotation, _read_box, _read_frame


class UADetracDataset(Dataset[tuple[Tensor, TargetDict]]):
    """Provide images, boxes, labels and metadata for selected video frames.

    Images keep their original size. Use video_ids to select videos, stride to
    sample frames and mask_ignored to hide ignore regions during training.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        video_ids: Sequence[str] | None = None,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        stride: int = 1,
        mask_ignored: bool = False,
        transforms: Compose | None = None,
    ) -> None:
        """Read XML labels for selected videos and frames; load images when requested."""
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'; select validation through video_ids")
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            raise ValueError("stride must be a positive integer")
        if not isinstance(mask_ignored, bool):
            raise ValueError("mask_ignored must be a boolean")

        self.root = Path(root).expanduser()
        self.split = split
        self.stride = stride
        self.mask_ignored = mask_ignored
        self.transforms = transforms
        self.class_names = tuple(class_names)
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must contain unique, non-empty class names")

        class_to_id = {name: idx for idx, name in enumerate(self.class_names)}

        # Folder names are repeated in the Kaggle dataset layout.
        self.image_root = self.root / "DETRAC-Images" / "DETRAC-Images"
        xml_folder = f"DETRAC-{split.title()}-Annotations-XML"
        xml_dir = self.root / xml_folder / xml_folder
        paths = {path.stem: path for path in sorted(xml_dir.glob("*.xml"))}
        if not paths:
            raise FileNotFoundError(f"No UA-DETRAC XML files found in {xml_dir}")

        selected = sorted(paths if video_ids is None else video_ids)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("video_ids must select at least one video without duplicates")

        missing = sorted(set(selected) - set(paths))
        if missing:
            raise ValueError(f"Unknown video_ids in {xml_dir}: {missing}")

        self.video_ids = tuple(selected)
        self._samples: list[_FrameAnnotation] = []
        self._sequence_attributes: dict[str, dict[str, str]] = {}
        self._ignored_regions: dict[str, np.ndarray] = {}

        # Read shared video attributes and ignore regions once per video.
        for video in selected:
            sequence = ET.parse(paths[video]).getroot()
            if sequence.tag != "sequence" or sequence.get("name") != video:
                raise ValueError(f"XML sequence name does not match filename: {paths[video]}")

            attributes = sequence.find("sequence_attribute")
            self._sequence_attributes[video] = dict(attributes.attrib) if attributes is not None else {}
            self._ignored_regions[video] = np.asarray(
                [_read_box(node, str(paths[video])) for node in sequence.findall("ignored_region/box")],
                dtype=np.float64,
            ).reshape(-1, 4)

            seen_frames: set[int] = set()
            for frame in sorted(sequence.findall("frame"), key=lambda node: int(node.attrib["num"])):
                number = int(frame.attrib["num"])
                if number in seen_frames:
                    raise ValueError(f"Duplicate frame {number} in {paths[video]}")
                seen_frames.add(number)

                # Select frame numbers 1, 1 + stride, 1 + 2 * stride, ...
                if (number - 1) % stride != 0:
                    continue

                self._samples.append(_read_frame(frame, video, paths[video], class_to_id))

    def __len__(self) -> int:
        """Return the number of selected frames with XML labels."""
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[Tensor, TargetDict]:
        """Return one RGB image and its boxes, labels and metadata; mask ignore regions if enabled."""
        sample = self._samples[index]
        path = self.image_root / sample.video_id / f"img{sample.frame_num:05d}.jpg"

        # Load an RGB image as [3, H, W] with values from 0 to 1.
        with Image.open(path) as source:
            image = ToTensor()(source)
        height, width = int(image.shape[1]), int(image.shape[2])

        # Clip boxes to the image and track which boxes remain valid.
        boxes, keep = _clip_xywh(sample.boxes_xywh, height, width)
        ignored_xywh = self._ignored_regions[sample.video_id]
        ignored, _ = _clip_xywh(ignored_xywh, height, width)

        if self.mask_ignored:
            # Import here to avoid circular imports between data and evaluation.
            from src.evaluation.ignore import mark_ignored_ground_truth

            # Remove boxes with at least 50% of their area inside ignore regions.
            train_keep = ~mark_ignored_ground_truth(boxes, ignored, threshold=0.5)
            keep[keep.nonzero(as_tuple=True)[0]] = train_keep
            boxes = boxes[train_keep]

        # Keep labels and metadata for the remaining boxes.
        kept_indices = keep.nonzero(as_tuple=True)[0].tolist()
        target: TargetDict = {
            "boxes": boxes,
            "boxes_xywh_original": torch.tensor(sample.boxes_xywh)[keep],
            "labels": torch.tensor(sample.labels, dtype=torch.int64)[keep],
            "image_id": index % len(self) + 1,
            "original_size": (height, width),
            "video_id": sample.video_id,
            "frame_num": sample.frame_num,
            "image_path": str(path),
            "density": sample.density,
            "sequence_attributes": dict(self._sequence_attributes[sample.video_id]),
            "ignored_regions": ignored,
            "ignored_regions_xywh_original": torch.tensor(ignored_xywh),
            "occlusions": copy.deepcopy([sample.occlusions[idx] for idx in kept_indices]),
            "occlusion_source": [sample.occlusion_source[idx] for idx in kept_indices],
        }
        target.update({key: torch.tensor(values)[keep] for key, values in sample.metadata.items()})

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        # Fill after color changes so ignore regions stay gray (0.5).
        if self.mask_ignored:
            for left, top, right, bottom in target["ignored_regions"].tolist():
                x0, y0 = int(np.floor(left)), int(np.floor(top))
                x1, y1 = int(np.ceil(right)), int(np.ceil(bottom))
                image[:, y0:y1, x0:x1] = 0.5

        return image, target
