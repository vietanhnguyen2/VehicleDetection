"""Shared pytest fixtures for the VehicleDetection multi-model test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import ExperimentConfig, load_experiment_config

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"


@pytest.fixture
def smoke_config(tmp_path: Path) -> ExperimentConfig:
    """Fast CPU ExperimentConfig pointing output_dir to an isolated temp directory."""
    return load_experiment_config(
        EXPERIMENTS_DIR / "smoke_dummy.yaml",
        overrides=[
            "device=cpu",
            f"output_dir={tmp_path.as_posix()}/smoke_run",
            "training.max_iterations=6",
            "training.validation_interval=3",
            "training.checkpoint.interval=3",
            "training.logging.log_interval=2",
            "training.logging.timing_iters=3",
            "data.image_size=[128, 128]",
            "model.input_size=[128, 128]",
            "model.min_size=128",
            "model.max_size=128",
            "benchmark.input_size=[128, 128]",
        ],
    )


@pytest.fixture
def sample_batch() -> tuple[list[torch.Tensor], list[dict]]:
    """Two canonical [3, H, W] float images and valid 0-based targets."""
    images = [
        torch.rand(3, 128, 160, dtype=torch.float32),
        torch.rand(3, 128, 160, dtype=torch.float32),
    ]
    targets = [
        {
            "boxes": torch.tensor([[10.0, 12.0, 34.0, 30.0], [60.0, 40.0, 140.0, 110.0]], dtype=torch.float32),
            "labels": torch.tensor([0, 2], dtype=torch.int64),
            "image_id": 1,
            "original_size": (128, 160),
        },
        {
            "boxes": torch.tensor([[20.0, 20.0, 70.0, 65.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "image_id": 2,
            "original_size": (128, 160),
        },
    ]
    return images, targets
