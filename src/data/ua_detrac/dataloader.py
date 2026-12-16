"""Create UA-DETRAC train, validation and test DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config.experiment import ExperimentConfig
from src.data.collate import detection_collate
from src.data.sampler import ResumableBatchSampler
from src.data.transform import (
    ColorJitter,
    Compose,
    GaussianBlur,
    RandomGrayscale,
    RandomHorizontalFlip,
    RandomScaleCrop,
)
from src.data.ua_detrac.dataset import UADetracDataset
from src.data.ua_detrac.utils import dataset_subdir


def build_ua_detrac_loaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Split videos by scene and create train, validation and test loaders from config."""
    if not config.data.root:
        raise ValueError("data.root must point to the UA-DETRAC dataset folder")

    # Read scene groups and class names from the split file.
    root = Path(config.data.root).expanduser()
    manifest = json.loads(Path(config.data.split_config).read_text(encoding="utf-8"))
    if tuple(manifest["classes"]) != config.model.class_names:
        raise ValueError("Split manifest classes must match model.class_names in the same order")

    groups = manifest["scene_groups"]
    val_groups = set(manifest["val_groups"])
    if not val_groups or not val_groups.issubset(groups):
        raise ValueError("Split manifest must select existing validation scene groups")

    all_videos = [video for videos in groups.values() for video in videos]
    if len(all_videos) != len(set(all_videos)):
        raise ValueError("Each training video must belong to exactly one scene group")

    # Check that scene groups match the available XML videos.
    train_folder = "DETRAC-Train-Annotations-XML"
    test_folder = "DETRAC-Test-Annotations-XML"
    train_xml = {path.stem for path in dataset_subdir(root, train_folder).glob("*.xml")}
    test_xml = {path.stem for path in dataset_subdir(root, test_folder).glob("*.xml")}
    if set(all_videos) != train_xml:
        raise ValueError("Split scene groups must cover exactly the available train XML videos")
    if train_xml & test_xml:
        raise ValueError("Official train/test XML directories contain overlapping video IDs")

    val_videos = sorted(video for group in val_groups for video in groups[group])
    train_videos = sorted(set(all_videos) - set(val_videos))

    # Random augmentation is only used for training.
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
        if config.data.color_jitter_prob > 0 and any((
            config.data.brightness, config.data.contrast, config.data.saturation,
        )):
            transforms.append(ColorJitter(
                brightness=config.data.brightness,
                contrast=config.data.contrast,
                saturation=config.data.saturation,
                p=config.data.color_jitter_prob,
            ))
        if config.data.blur_prob > 0:
            transforms.append(GaussianBlur(
                kernel_size=config.data.blur_kernel_size,
                sigma=config.data.blur_sigma,
                p=config.data.blur_prob,
            ))
        if config.data.grayscale_prob > 0:
            transforms.append(RandomGrayscale(p=config.data.grayscale_prob))

    # Mask ignore regions only in the training dataset.
    train_ds = UADetracDataset(
        root,
        video_ids=train_videos,
        class_names=config.model.class_names,
        stride=config.data.train_stride,
        mask_ignored=config.data.mask_ignored_on_train,
        transforms=Compose(transforms),
    )
    val_ds = UADetracDataset(
        root,
        video_ids=val_videos,
        class_names=config.model.class_names,
        stride=config.data.val_stride,
    )
    test_ds = UADetracDataset(
        root,
        split="test",
        class_names=config.model.class_names,
        stride=config.data.test_stride,
    )
    if not len(train_ds) or not len(val_ds) or not len(test_ds):
        raise ValueError("UA-DETRAC train, val and test must each contain sampled XML frames")

    loader_options = {
        "num_workers": config.loader.num_workers,
        "pin_memory": config.loader.pin_memory,
        "collate_fn": detection_collate,
    }

    # Use a resumable sampler to continue from a saved training batch.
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

    # Keep frame order and the last batch for validation and testing.
    # Use separate random seeds for each loader.
    val_loader = DataLoader(
        val_ds,
        batch_size=config.loader.eval_batch_size,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(config.seed + 1),
        **loader_options,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.loader.eval_batch_size,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator().manual_seed(config.seed + 2),
        **loader_options,
    )

    return train_loader, val_loader, test_loader
