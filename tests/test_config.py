"""Tests for modular dataclass configs, YAML presets, and CLI overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    ExperimentConfig,
    ModelConfig,
    apply_overrides,
    load_experiment_config,
    save_experiment_config,
)

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "configs" / "experiments"


@pytest.mark.parametrize(
    "filename",
    [
        "smoke_dummy.yaml",
        "faster_rcnn_r50_fpn.yaml",
        "fcos_r50_fpn.yaml",
        "retinanet_r50_fpn.yaml",
        "detr_r50.yaml",
        "yolo11m.yaml",
        "yolo26m.yaml",
        "fcos_r50_fpn_p2.yaml",
        "retinanet_r50_fpn_small_giou.yaml",
        "faster_rcnn_r50_fpn_small_nwd_ua_detrac.yaml",
        "yolo26m_small_nwd.yaml",
    ],
)
def test_all_experiment_presets_load_and_roundtrip(filename: str, tmp_path: Path) -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / filename)
    assert cfg.model.num_classes == 4
    assert cfg.model.class_names == ("car", "bus", "van", "others")

    json_copy = tmp_path / f"{cfg.experiment_id}.json"
    yaml_copy = tmp_path / f"{cfg.experiment_id}.yaml"
    save_experiment_config(cfg, json_copy)
    save_experiment_config(cfg, yaml_copy)

    assert load_experiment_config(json_copy) == cfg
    assert load_experiment_config(yaml_copy) == cfg


@pytest.mark.parametrize(
    "filename",
    [
        "fcos_r50_fpn_soict.yaml",
        "retinanet_r50_fpn_soict.yaml",
        "detr_r50_soict.yaml",
        "yolo26m_soict.yaml",
        "fcos_r50_fpn_p2_soict.yaml",
        "retinanet_r50_fpn_small_giou_soict.yaml",
        "faster_rcnn_r50_fpn_small_nwd_soict.yaml",
        "yolo26m_small_nwd_soict.yaml",
    ],
)
def test_soict_experiment_presets_load_and_roundtrip(filename: str, tmp_path: Path) -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / filename)
    assert cfg.data.dataset == "soict"
    assert cfg.model.num_classes == 4
    assert cfg.model.class_names == ("car", "motorbike", "tourist bus", "truck")

    json_copy = tmp_path / f"{cfg.experiment_id}.json"
    yaml_copy = tmp_path / f"{cfg.experiment_id}.yaml"
    save_experiment_config(cfg, json_copy)
    save_experiment_config(cfg, yaml_copy)

    assert load_experiment_config(json_copy) == cfg
    assert load_experiment_config(yaml_copy) == cfg


def test_apply_overrides_nested_paths() -> None:
    base = {"training": {"max_iterations": 100, "optimizer": {"lr": 0.01}}, "seed": 1}
    updated = apply_overrides(
        base,
        ["training.optimizer.lr=0.002", "training.max_iterations=50", "seed=99", "model.extra.k=true"],
    )
    assert updated["training"]["optimizer"]["lr"] == pytest.approx(0.002)
    assert updated["training"]["max_iterations"] == 50
    assert updated["seed"] == 99
    assert updated["model"]["extra"]["k"] is True
    assert base["seed"] == 1  # Original untouched


def test_unknown_config_key_raises() -> None:
    with pytest.raises(ValueError, match="Unknown configuration key"):
        ExperimentConfig.from_dict({"not_a_field": 123})


def test_model_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        ModelConfig(num_classes=3, class_names=("car", "bus"))
    with pytest.raises(ValueError, match="min_size"):
        ModelConfig(min_size=800, max_size=640)
    with pytest.raises(ValueError, match="score_thresh"):
        ModelConfig(score_thresh=1.5)


@pytest.mark.parametrize("key,value", [
    ("horizontal_flip_prob", -0.1),
    ("horizontal_flip_prob", 1.1),
    ("horizontal_flip_prob", float("nan")),
    ("brightness", -1),
    ("contrast", float("inf")),
    ("saturation", True),
    ("augment_enabled", 1),
    ("color_jitter_prob", 1.1),
    ("blur_prob", -0.1),
    ("grayscale_prob", float("nan")),
    ("blur_kernel_size", 2),
    ("blur_sigma", [2.0, 0.1]),
])
def test_data_augmentation_config_rejects_invalid_values(key: str, value) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"data": {key: value}})


def test_data_augmentation_settings_roundtrip_through_yaml(tmp_path: Path) -> None:
    config = ExperimentConfig.from_dict({"data": {
        "horizontal_flip_prob": 0.5, "brightness": 0.2, "contrast": 0.3, "saturation": 0.1,
        "augment_enabled": True, "color_jitter_prob": 0.8,
        "blur_prob": 0.2, "blur_kernel_size": 5, "blur_sigma": [0.2, 1.5], "grayscale_prob": 0.1,
    }})
    path = tmp_path / "augmentation.yaml"
    save_experiment_config(config, path)
    restored = load_experiment_config(path)
    assert restored.data.horizontal_flip_prob == 0.5
    assert restored.data.brightness == 0.2
    assert restored.data.contrast == 0.3
    assert restored.data.saturation == 0.1
    assert restored.data.augment_enabled is True
    assert restored.data.color_jitter_prob == 0.8
    assert restored.data.blur_prob == 0.2 and restored.data.blur_kernel_size == 5
    assert restored.data.blur_sigma == (0.2, 1.5)
    assert restored.data.grayscale_prob == 0.1
