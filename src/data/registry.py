"""Dataset registry decoupling training/evaluation from concrete dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from torch.utils.data import DataLoader

from src.config.experiment import ExperimentConfig
from src.data.dummy import build_dummy_loaders

DatasetBuilder = Callable[[ExperimentConfig], tuple[DataLoader, DataLoader, DataLoader | None]]


@dataclass(frozen=True)
class DataLoaderBundle:
    """Train, validation, and optional test DataLoaders returned by dataset builders."""

    train: DataLoader
    val: DataLoader
    test: DataLoader | None
    class_names: tuple[str, ...]


class DatasetRegistry:
    """Registry mapping dataset identifiers (e.g. 'dummy', 'ua_detrac') to loader builders."""

    def __init__(self) -> None:
        self._builders: dict[str, DatasetBuilder] = {}

    def register(self, name: str) -> Callable[[DatasetBuilder], DatasetBuilder]:
        key = name.strip().lower()
        if not key:
            raise ValueError("dataset name must be non-empty")

        def decorator(builder: DatasetBuilder) -> DatasetBuilder:
            if key in self._builders:
                raise ValueError(f"dataset {key!r} is already registered")
            self._builders[key] = builder
            return builder

        return decorator

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))

    def build(self, config: ExperimentConfig) -> DataLoaderBundle:
        key = config.data.dataset.strip().lower()
        if key not in self._builders:
            available = ", ".join(self.names()) or "<none>"
            raise KeyError(f"Unknown dataset {key!r}. Available datasets: {available}")
        train_loader, val_loader, test_loader = self._builders[key](config)
        return DataLoaderBundle(
            train=train_loader,
            val=val_loader,
            test=test_loader,
            class_names=config.model.class_names,
        )


DATASET_REGISTRY = DatasetRegistry()
DATASET_REGISTRY.register("dummy")(build_dummy_loaders)


@DATASET_REGISTRY.register("ua_detrac")
def _ua_detrac_placeholder(config: ExperimentConfig):
    raise NotImplementedError(
        "The UA-DETRAC dataloader is intentionally deferred to the dataset feature PR "
        "(e.g. `feat/ua-detrac-dataloader`). To smoke-test any detector architecture right now, "
        "override `data.dataset=dummy`."
    )


def build_dataloaders(config: ExperimentConfig) -> DataLoaderBundle:
    """Build train/val/(optional)test loaders for `config.data.dataset`."""
    return DATASET_REGISTRY.build(config)
