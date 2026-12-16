"""Deterministic synthetic detection dataset for model smoke tests and CI.

Generates synthetic RGB images and valid bounding boxes with optional UA-DETRAC
research metadata (video_id, ignored_regions, occlusion_ratio, occlusion_source)
so any registered detector architecture can be trained, resumed, evaluated, and
benchmarked without requiring the real UA-DETRAC dataset on disk.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.config.experiment import ExperimentConfig
from src.data.collate import detection_collate
from src.data.sampler import ResumableBatchSampler


class DummyDetectionDataset(Dataset[tuple[Tensor, dict[str, Any]]]):
    """Synthetic object detection dataset following the canonical target contract."""

    def __init__(
        self,
        num_samples: int = 16,
        *,
        image_size: tuple[int, int] = (256, 256),
        num_classes: int = 4,
        seed: int = 42,
        split: str = "train",
        include_metadata: bool = True,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self.num_samples = num_samples
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.num_classes = num_classes
        self.seed = seed
        self.split = split
        self.include_metadata = include_metadata

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Any]]:
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        h, w = self.image_size
        rng = random.Random(self.seed * 100_003 + index * 997 + hash(self.split) % 997)
        gen = torch.Generator().manual_seed(self.seed * 10_007 + index)

        # Mild background texture in [0.05, 0.25]
        image = torch.rand((3, h, w), generator=gen, dtype=torch.float32) * 0.2 + 0.05

        num_boxes = rng.randint(1, 4)
        boxes_list: list[list[float]] = []
        labels_list: list[int] = []
        occ_ratios: list[float] = []
        occ_sources: list[str] = []

        # Paint bright class-colored rectangles at known positions so learnable
        # detectors can actually reduce loss on synthetic smoke runs.
        for b_idx in range(num_boxes):
            # Mix small (<32 px) and medium/large boxes to exercise size stratification.
            if b_idx == 0:
                bw = rng.randint(16, min(28, max(18, w // 4)))
                bh = rng.randint(14, min(28, max(16, h // 4)))
            else:
                bw = rng.randint(max(24, w // 8), max(36, w // 3))
                bh = rng.randint(max(20, h // 8), max(32, h // 3))
            x1 = rng.randint(4, max(5, w - bw - 4))
            y1 = rng.randint(4, max(5, h - bh - 4))
            x2 = min(w - 1, x1 + bw)
            y2 = min(h - 1, y1 + bh)
            label = rng.randrange(self.num_classes)

            color = torch.tensor(
                [
                    0.3 + 0.6 * ((label + 1) % 3 == 0),
                    0.3 + 0.6 * ((label + 1) % 3 == 1),
                    0.3 + 0.6 * ((label + 1) % 3 == 2),
                ],
                dtype=torch.float32,
            )[:, None, None]
            image[:, y1:y2, x1:x2] = color

            boxes_list.append([float(x1), float(y1), float(x2), float(y2)])
            labels_list.append(label)

            occ_draw = rng.random()
            if occ_draw < 0.5:
                occ_ratios.append(0.0)
                occ_sources.append("none")
            elif occ_draw < 0.8:
                occ_ratios.append(round(rng.uniform(0.05, 0.45), 3))
                occ_sources.append("vehicle")
            else:
                occ_ratios.append(round(rng.uniform(0.55, 0.85), 3))
                occ_sources.append("background")

        target: dict[str, Any] = {
            "boxes": torch.tensor(boxes_list, dtype=torch.float32),
            "labels": torch.tensor(labels_list, dtype=torch.int64),
            "image_id": index + 1,
            "original_size": (h, w),
        }
        if self.include_metadata:
            # Place a small ignored region in top-right corner to exercise D6 ignore filtering.
            ign_x1, ign_y1 = float(max(0, w - 16)), 0.0
            ign_x2, ign_y2 = float(w), float(min(h, 16))
            target.update(
                {
                    "video_id": f"SYN_{index // 4:03d}",
                    "frame_num": (index % 4) * 10 + 1,
                    "ignored_regions": torch.tensor([[ign_x1, ign_y1, ign_x2, ign_y2]], dtype=torch.float32),
                    "occlusion_ratio": torch.tensor(occ_ratios, dtype=torch.float32),
                    "occlusion_source": occ_sources,
                }
            )
        return image, target


def build_dummy_loaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Build synthetic train and val DataLoaders honoring ExperimentConfig settings."""
    train_ds = DummyDetectionDataset(
        num_samples=config.data.num_train_samples,
        image_size=config.data.image_size,
        num_classes=config.model.num_classes,
        seed=config.seed,
        split="train",
    )
    val_ds = DummyDetectionDataset(
        num_samples=config.data.num_val_samples,
        image_size=config.data.image_size,
        num_classes=config.model.num_classes,
        seed=config.seed + 1,
        split="val",
    )

    if config.loader.resumable:
        sampler = ResumableBatchSampler(
            len(train_ds),
            config.loader.train_batch_size,
            shuffle=config.loader.shuffle_train,
            drop_last=config.loader.drop_last_train,
            seed=config.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=config.loader.num_workers,
            pin_memory=config.loader.pin_memory,
            collate_fn=detection_collate,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=config.loader.train_batch_size,
            shuffle=config.loader.shuffle_train,
            drop_last=config.loader.drop_last_train,
            num_workers=config.loader.num_workers,
            pin_memory=config.loader.pin_memory,
            collate_fn=detection_collate,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.loader.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        collate_fn=detection_collate,
    )
    return train_loader, val_loader, None
