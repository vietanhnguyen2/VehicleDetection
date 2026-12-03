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
        "detr_r50.yaml",
        "yolo11m.yaml",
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
