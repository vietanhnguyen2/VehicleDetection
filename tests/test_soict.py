"""Tests for the SOICT Hackathon 2024 Roboflow COCO dataset and DataLoader builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.config import load_experiment_config
from src.data import (
    DATASET_REGISTRY,
    DEFAULT_SOICT_CLASS_NAMES,
    SOICTDataset,
    build_dataloaders,
    resolve_soict_root,
    validate_images,
    validate_targets,
)
from src.detectors import build_detector
from src.evaluation import DetectionEvaluator

REAL_SOICT_ROOT = Path(__file__).resolve().parents[1] / "SOICT_Hackathon_Data"


def _write_coco_split(
    split_dir: Path,
    *,
    images: list[dict],
    annotations: list[dict],
    categories: list[dict] | None = None,
    create_images: bool = True,
) -> Path:
    split_dir.mkdir(parents=True, exist_ok=True)
    if categories is None:
        categories = [
            {"id": 0, "name": "vehicles", "supercategory": "none"},
            {"id": 1, "name": "car", "supercategory": "vehicles"},
            {"id": 2, "name": "motorbike", "supercategory": "vehicles"},
            {"id": 3, "name": "tourist bus", "supercategory": "vehicles"},
            {"id": 4, "name": "truck", "supercategory": "vehicles"},
        ]
    if create_images:
        for item in images:
            Image.new("RGB", (item["width"], item["height"]), (220, 40, 20)).save(
                split_dir / item["file_name"]
            )
    ann_path = split_dir / "_annotations.coco.json"
    ann_path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}),
        encoding="utf-8",
    )
    return ann_path


def _create_mini_soict(root: Path, *, include_test: bool = True) -> Path:
    _write_coco_split(
        root / "train",
        images=[
            {"id": 0, "file_name": "cam_01_00010_jpg.rf.aaa.jpg", "width": 80, "height": 48},
            {"id": 1, "file_name": "cam_02_00025_jpg.rf.bbb.jpg", "width": 80, "height": 48},
            {"id": 2, "file_name": "cam_04_00030_jpg.rf.ccc.jpg", "width": 80, "height": 48},
        ],
        annotations=[
            {"id": 0, "image_id": 0, "category_id": 2, "bbox": [10.0, 8.0, 20.0, 12.0]},
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [-4.0, 4.0, 14.0, 10.0]},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [20.0, 10.0, 30.0, 20.0]},
            {"id": 3, "image_id": 2, "category_id": 4, "bbox": [5.0, 5.0, 16.0, 14.0]},
        ],
    )
    _write_coco_split(
        root / "valid",
        images=[
            {"id": 0, "file_name": "cam_06_00100_jpg.rf.ddd.jpg", "width": 80, "height": 48},
            {"id": 1, "file_name": "cam_07_00105_jpg.rf.eee.jpg", "width": 80, "height": 48},
        ],
        annotations=[
            {"id": 0, "image_id": 0, "category_id": 2, "bbox": [12.0, 6.0, 18.0, 16.0]},
            # Image 1 intentionally has 0 annotations (matching the real SOICT test edge case).
        ],
    )
    if include_test:
        _write_coco_split(
            root / "test",
            images=[
                {"id": 0, "file_name": "cam_09_00200_jpg.rf.fff.jpg", "width": 80, "height": 48},
            ],
            annotations=[
                {"id": 0, "image_id": 0, "category_id": 1, "bbox": [15.0, 10.0, 24.0, 18.0]},
            ],
        )
    return root


def test_reads_roboflow_coco_samples_and_ignores_parent_supercategory(tmp_path: Path) -> None:
    _create_mini_soict(tmp_path)
    dataset = SOICTDataset(tmp_path, split="train")

    assert len(dataset) == 3
    image, target = dataset[0]
    validate_images([image])
    validate_targets([target], num_classes=4)
    assert image.shape == (3, 48, 80)
    assert image.dtype == torch.float32
    assert float(image[0].mean()) > float(image[2].mean())  # RGB order
    # Box 1 clipped from x=-4, w=14 -> [0, 4, 10, 14]
    assert target["boxes"].tolist() == [[10.0, 8.0, 30.0, 20.0], [0.0, 4.0, 10.0, 14.0]]
    # category_id 2 -> motorbike (idx 1), category_id 1 -> car (idx 0)
    assert target["labels"].tolist() == [1, 0]
    assert target["original_size"] == (48, 80)
    assert target["video_id"] == "cam_01"
    assert target["frame_num"] == 10
    assert target["image_id"] == 1


def test_handles_zero_annotation_images_and_val_alias(tmp_path: Path) -> None:
    _create_mini_soict(tmp_path)
    val_ds = SOICTDataset(tmp_path, split="val")

    assert len(val_ds) == 2
    img_empty, tgt_empty = val_ds[1]
    validate_images([img_empty])
    validate_targets([tgt_empty], num_classes=4)
    assert tgt_empty["boxes"].shape == (0, 4)
    assert tgt_empty["labels"].shape == (0,)
    assert tgt_empty["video_id"] == "cam_07"
    assert tgt_empty["frame_num"] == 105


def test_resolve_soict_root_unwraps_single_nested_kaggle_folder(tmp_path: Path) -> None:
    nested = _create_mini_soict(tmp_path / "SOICT_Hackathon_Data")
    assert resolve_soict_root(tmp_path) == nested
    ds = SOICTDataset(tmp_path, split="train")
    assert len(ds) == 3


def test_stride_and_validation_errors(tmp_path: Path) -> None:
    _create_mini_soict(tmp_path)
    assert len(SOICTDataset(tmp_path, split="train", stride=2)) == 2

    with pytest.raises(ValueError, match="stride"):
        SOICTDataset(tmp_path, split="train", stride=0)

    # Annotation referencing unused parent supercategory id=0 must fail loudly.
    bad_root = tmp_path / "bad_cat"
    _write_coco_split(
        bad_root / "train",
        images=[{"id": 0, "file_name": "cam_01_00001.jpg", "width": 64, "height": 64}],
        annotations=[{"id": 0, "image_id": 0, "category_id": 0, "bbox": [4, 4, 12, 12]}],
    )
    with pytest.raises(ValueError, match="unmapped category_id=0"):
        SOICTDataset(bad_root, split="train")


def test_registry_builds_soict_loaders_and_runs_fcos_plus_evaluator(tmp_path: Path) -> None:
    assert "soict" in DATASET_REGISTRY.names()
    assert "ua_detrac" in DATASET_REGISTRY.names()

    _create_mini_soict(tmp_path, include_test=True)
    config_path = Path(__file__).resolve().parents[1] / "configs/experiments/fcos_r50_fpn_soict.yaml"
    config = load_experiment_config(
        config_path,
        overrides=[
            f"data.root={tmp_path.as_posix()}",
            "loader.num_workers=0",
            "loader.pin_memory=false",
            "loader.train_batch_size=2",
            "loader.eval_batch_size=2",
            "model.pretrained_backbone=false",
            "model.min_size=64",
            "model.max_size=128",
            "device=cpu",
        ],
    )

    bundle = build_dataloaders(config)
    assert bundle.class_names == DEFAULT_SOICT_CLASS_NAMES
    assert len(bundle.train.dataset) == 3
    assert len(bundle.val.dataset) == 2
    assert bundle.test is not None
    assert len(bundle.test.dataset) == 1

    detector = build_detector(config.model)
    detector.train()
    images, targets = next(iter(bundle.train))
    step_out = detector.compute_loss(images, targets)
    assert torch.isfinite(step_out.total_loss)

    evaluator = DetectionEvaluator(
        class_names=config.model.class_names,
        backend="simple",
        apply_ignore_regions=False,
        compute_subgroups=True,
    )
    detector.eval()
    for val_images, val_targets in bundle.val:
        preds = detector.predict(val_images)
        evaluator.update(preds, val_targets)
    metrics = evaluator.compute()
    assert "map" in metrics
    assert set(metrics["per_class"].keys()) == set(DEFAULT_SOICT_CLASS_NAMES)


def test_build_soict_loaders_allows_missing_test_split(tmp_path: Path) -> None:
    _create_mini_soict(tmp_path, include_test=False)
    config_path = Path(__file__).resolve().parents[1] / "configs/experiments/fcos_r50_fpn_soict.yaml"
    config = load_experiment_config(
        config_path,
        overrides=[
            f"data.root={tmp_path.as_posix()}",
            "loader.num_workers=0",
            "loader.pin_memory=false",
            "loader.train_batch_size=2",
        ],
    )
    bundle = build_dataloaders(config)
    assert bundle.test is None


@pytest.mark.skipif(not REAL_SOICT_ROOT.is_dir(), reason="Local SOICT_Hackathon_Data not present")
def test_real_soict_hackathon_data_smoke() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs/experiments/fcos_r50_fpn_soict.yaml"
    config = load_experiment_config(
        config_path,
        overrides=[
            f"data.root={REAL_SOICT_ROOT.as_posix()}",
            "loader.num_workers=0",
            "loader.pin_memory=false",
            "loader.train_batch_size=2",
            "loader.eval_batch_size=2",
        ],
    )
    bundle = build_dataloaders(config)
    assert len(bundle.train.dataset) == 4804
    assert len(bundle.val.dataset) == 1407
    assert bundle.test is not None
    assert len(bundle.test.dataset) == 681

    for loader in (bundle.train, bundle.val, bundle.test):
        images, targets = next(iter(loader))
        validate_images(images)
        validate_targets(targets, num_classes=4)
        assert images[0].shape == (3, 720, 1280)
