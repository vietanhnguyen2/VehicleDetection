"""Create SOICT Hackathon train, validation, and optional test DataLoaders."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.config.experiment import ExperimentConfig
from src.data.collate import detection_collate
from src.data.sampler import ResumableBatchSampler
from src.data.soict.dataset import SOICTDataset, _has_split_coco, resolve_soict_root
from src.data.transform import (
    ColorJitter,
    Compose,
    GaussianBlur,
    RandomGrayscale,
    RandomHorizontalFlip,
    RandomScaleCrop,
)


def build_soict_loaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Create train, validation, and optional test DataLoaders for SOICT COCO exports."""
    if not config.data.root:
        raise ValueError("data.root must point to the SOICT COCO dataset folder")

    root = resolve_soict_root(config.data.root)

    transforms = []
    if config.data.augment_enabled:
        if config.data.horizontal_flip_prob > 0:
            transforms.append(RandomHorizontalFlip(p=config.data.horizontal_flip_prob))
        if config.data.scale_jitter_prob > 0:
            transforms.append(
                RandomScaleCrop(
                    scale_range=config.data.scale_jitter_range,
                    p=config.data.scale_jitter_prob,
                )
            )
        if config.data.color_jitter_prob > 0 and any(
            (config.data.brightness, config.data.contrast, config.data.saturation)
        ):
            transforms.append(
                ColorJitter(
                    brightness=config.data.brightness,
                    contrast=config.data.contrast,
                    saturation=config.data.saturation,
                    p=config.data.color_jitter_prob,
                )
            )
        if config.data.blur_prob > 0:
            transforms.append(
                GaussianBlur(
                    kernel_size=config.data.blur_kernel_size,
                    sigma=config.data.blur_sigma,
                    p=config.data.blur_prob,
                )
            )
        if config.data.grayscale_prob > 0:
            transforms.append(RandomGrayscale(p=config.data.grayscale_prob))

    train_ds = SOICTDataset(
        root,
        split="train",
        class_names=config.model.class_names,
        stride=config.data.train_stride,
        transforms=Compose(transforms) if transforms else None,
    )
    val_ds = SOICTDataset(
        root,
        split="val",
        class_names=config.model.class_names,
        stride=config.data.val_stride,
    )
    test_ds = (
        SOICTDataset(
            root,
            split="test",
            class_names=config.model.class_names,
            stride=config.data.test_stride,
        )
        if _has_split_coco(root, "test")
        else None
    )

    if not len(train_ds) or not len(val_ds):
        raise ValueError("SOICT train and val splits must each contain at least one image")
    if test_ds is not None and not len(test_ds):
        raise ValueError("SOICT test split must contain at least one image when present")

    loader_options = {
        "num_workers": config.loader.num_workers,
        "pin_memory": config.loader.pin_memory,
        "collate_fn": detection_collate,
    }

    train_generator = torch.Generator().manual_seed(config.seed)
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
            generator=train_generator,
            **loader_options,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=config.loader.train_batch_size,
            shuffle=config.loader.shuffle_train,
            drop_last=config.loader.drop_last_train,
            generator=train_generator,
            **loader_options,
        )

    if len(train_loader) == 0:
        raise ValueError("No training batches: reduce train_batch_size or disable drop_last_train")

    val_loader = DataLoader(
        val_ds,
        batch_size=config.loader.eval_batch_size,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(config.seed + 1),
        **loader_options,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=config.loader.eval_batch_size,
            shuffle=False,
            drop_last=False,
            generator=torch.Generator().manual_seed(config.seed + 2),
            **loader_options,
        )
        if test_ds is not None
        else None
    )

    return train_loader, val_loader, test_loader
