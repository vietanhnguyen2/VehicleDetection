"""Dataset and DataLoader configuration contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DataConfig:
    """Dataset selection and sampling settings (data pipeline plugs in via registry)."""

    dataset: str = "dummy"
    root: str | None = None
    split_config: str = "configs/ua_detrac_split.json"
    train_stride: int = 10
    val_stride: int = 10
    test_stride: int = 1
    mask_ignored_on_train: bool = True
    # Synthetic dataset defaults for smoke tests before connecting real data.
    num_train_samples: int = 32
    num_val_samples: int = 8
    image_size: tuple[int, int] = (256, 256)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("data.dataset must be a non-empty string")
        self.dataset = self.dataset.strip().lower()
        for name in ("train_stride", "val_stride", "test_stride"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"data.{name} must be a positive integer")
        for name in ("num_train_samples", "num_val_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"data.{name} must be a positive integer")
        if len(self.image_size) != 2:
            raise ValueError("data.image_size must be a (height, width) pair")
        h, w = int(self.image_size[0]), int(self.image_size[1])
        if h <= 0 or w <= 0:
            raise ValueError("data.image_size dimensions must be positive")
        self.image_size = (h, w)
        if not isinstance(self.extra, dict):
            raise ValueError("data.extra must be a dictionary")


@dataclass
class LoaderConfig:
    """Batching and worker settings for training and evaluation DataLoaders."""

    train_batch_size: int = 4
    eval_batch_size: int = 4
    num_workers: int = 0
    pin_memory: bool = False
    shuffle_train: bool = True
    drop_last_train: bool = False
    resumable: bool = True

    def __post_init__(self) -> None:
        for name in ("train_batch_size", "eval_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"loader.{name} must be a positive integer")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError("loader.num_workers must be a non-negative integer")
