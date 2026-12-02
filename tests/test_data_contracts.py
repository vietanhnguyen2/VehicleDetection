"""Tests for canonical data contracts, collation, ResumableBatchSampler, and dataset registry."""

from __future__ import annotations

import pytest
import torch

from src.config import ExperimentConfig
from src.data import (
    DATASET_REGISTRY,
    DetectionPrediction,
    DummyDetectionDataset,
    ResumableBatchSampler,
    batch_images,
    build_dataloaders,
    detection_collate,
    validate_images,
    validate_targets,
)


def test_batch_images_pads_top_left_to_divisible() -> None:
    img_a = torch.ones(3, 50, 70)
    img_b = torch.full((3, 65, 60), 2.0)
    batched, sizes = batch_images([img_a, img_b], size_divisible=32)
    assert sizes == [(50, 70), (65, 60)]
    assert batched.shape == (2, 3, 96, 96)
    assert torch.equal(batched[0, :, :50, :70], img_a)
    assert float(batched[0, :, 50:, :].abs().sum()) == 0.0
    assert torch.equal(batched[1, :, :65, :60], img_b)


def test_resumable_batch_sampler_recovers_exact_order_and_cursor() -> None:
    sampler = ResumableBatchSampler(10, batch_size=3, shuffle=True, drop_last=False, seed=7)
    iterator = iter(sampler)
    first = next(iterator)
    sampler.mark_batch_complete()
    second = next(iterator)
    # Do NOT mark `second` complete before snapshotting — resume must replay `second`.
    snapshot = sampler.state_dict()
    third = next(iterator)

    restored = ResumableBatchSampler(10, batch_size=3, shuffle=True, drop_last=False, seed=999)
    restored.load_state_dict(snapshot)
    remaining = list(iter(restored))
    assert remaining[0] == second
    assert remaining[1] == third
    assert sorted(first + sum(remaining, [])) == list(range(10))


def test_contracts_validate_strictly() -> None:
    valid_img = [torch.rand(3, 32, 32)]
    assert len(validate_images(valid_img)) == 1

    with pytest.raises(ValueError, match="floating-point"):
        validate_images([torch.zeros(3, 32, 32, dtype=torch.uint8)])

    bad_target = {
        "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]),
        "labels": torch.tensor([4], dtype=torch.int64),
        "image_id": 1,
        "original_size": (32, 32),
    }
    with pytest.raises(ValueError, match="0-based"):
        validate_targets([bad_target], num_classes=4)

    pred = DetectionPrediction(
        boxes=torch.tensor([[1.0, 2.0, 10.0, 20.0]]),
        scores=torch.tensor([0.9]),
        labels=torch.tensor([0], dtype=torch.int64),
    )
    assert set(pred.as_dict()) == {"boxes", "scores", "labels"}


def test_dummy_dataset_and_registry_slots() -> None:
    ds = DummyDetectionDataset(num_samples=5, image_size=(96, 128), num_classes=4, seed=11)
    images, targets = detection_collate([ds[0], ds[1]])
    validate_images(images)
    validate_targets(targets, num_classes=4)
    assert "ignored_regions" in targets[0]
    assert "occlusion_ratio" in targets[0]

    assert {"dummy", "ua_detrac"}.issubset(set(DATASET_REGISTRY.names()))
    cfg = ExperimentConfig()
    bundle = build_dataloaders(cfg)
    assert len(bundle.train.dataset) == cfg.data.num_train_samples

    cfg_detrac = ExperimentConfig.from_dict({"data": {"dataset": "ua_detrac"}})
    with pytest.raises(NotImplementedError, match="feat/ua-detrac-dataloader"):
        build_dataloaders(cfg_detrac)
