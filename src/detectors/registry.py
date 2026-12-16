"""Registry mapping architecture names to BaseDetectorAdapter factories."""

from __future__ import annotations

from typing import Callable

from src.config.model import ModelConfig
from src.detectors.base import BaseDetectorAdapter

DetectorFactory = Callable[[ModelConfig], BaseDetectorAdapter]


class ModelRegistry:
    """Central registry for detector architectures and experimental variants."""

    def __init__(self) -> None:
        self._factories: dict[str, DetectorFactory] = {}

    def register(self, name: str) -> Callable[[DetectorFactory], DetectorFactory]:
        key = name.strip().lower()
        if not key:
            raise ValueError("detector architecture name must be non-empty")

        def decorator(factory: DetectorFactory) -> DetectorFactory:
            if key in self._factories:
                raise ValueError(f"detector architecture {key!r} is already registered")
            self._factories[key] = factory
            return factory

        return decorator

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def build(self, model_config: ModelConfig) -> BaseDetectorAdapter:
        key = model_config.architecture.strip().lower()
        if key not in self._factories:
            available = ", ".join(self.names()) or "<none>"
            raise KeyError(
                f"Unknown detector architecture {key!r}. Registered architectures: {available}"
            )
        adapter = self._factories[key](model_config)
        if not isinstance(adapter, BaseDetectorAdapter):
            raise TypeError(
                f"Registered factory for {key!r} must return a BaseDetectorAdapter, "
                f"got {type(adapter).__name__}"
            )
        return adapter


MODEL_REGISTRY = ModelRegistry()


def register_detector(name: str) -> Callable[[DetectorFactory], DetectorFactory]:
    """Decorator to register a detector adapter class or factory by architecture name."""
    return MODEL_REGISTRY.register(name)


def build_detector(model_config: ModelConfig) -> BaseDetectorAdapter:
    """Instantiate a registered BaseDetectorAdapter from a ModelConfig."""
    return MODEL_REGISTRY.build(model_config)
