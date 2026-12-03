"""Top-level ExperimentConfig with strict YAML/JSON loading and CLI overrides."""

from __future__ import annotations

import copy
import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, get_args, get_origin, get_type_hints

import yaml

from src.config.data import DataConfig, LoaderConfig
from src.config.evaluation import BenchmarkConfig, EvalConfig
from src.config.model import ModelConfig
from src.config.training import (
    CheckpointConfig,
    EarlyStoppingConfig,
    LoggingConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)


def _convert_value(value: Any, annotation: Any) -> Any:
    """Recursively instantiate nested dataclasses and normalize tuples."""
    if value is None:
        return None
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Unwrap Optional[T] / T | None
    if origin is not None and type(None) in args:
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _convert_value(value, non_none[0])

    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected mapping for {annotation.__name__}, got {type(value).__name__}")
        return _from_dict(annotation, value)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Expected sequence for tuple field, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert_value(item, args[0]) for item in value)
        if args and len(args) == len(value):
            return tuple(_convert_value(item, item_type) for item, item_type in zip(value, args))
        return tuple(value)

    if origin is dict:
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected mapping for dict field, got {type(value).__name__}")
        return dict(value)

    return value


def _from_dict(cls: type, data: Mapping[str, Any]) -> Any:
    """Instantiate a dataclass from a dict while rejecting unknown keys."""
    if not isinstance(data, Mapping):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    valid_fields = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(valid_fields))
    if unknown:
        raise ValueError(f"Unknown configuration key(s) for {cls.__name__}: {unknown}")

    kwargs: dict[str, Any] = {}
    for name, f in valid_fields.items():
        if name in data:
            kwargs[name] = _convert_value(data[name], hints.get(name, f.type))
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ValueError(f"Missing required configuration key: {cls.__name__}.{name}")
    return cls(**kwargs)


def _serialize(obj: Any) -> Any:
    """Convert dataclasses and tuples into JSON/YAML-safe primitives."""
    if is_dataclass(obj):
        return _serialize(asdict(obj))
    if isinstance(obj, tuple):
        return [_serialize(item) for item in obj]
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): _serialize(value) for key, value in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _parse_override_value(raw: str) -> Any:
    """Parse a CLI override string using YAML scalar/list rules."""
    return yaml.safe_load(raw)


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply dot-separated key=value overrides onto a nested config dictionary."""
    updated = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected key.path=value")
        key_path, raw_value = item.split("=", 1)
        parts = [part.strip() for part in key_path.split(".") if part.strip()]
        if not parts:
            raise ValueError(f"Invalid override key path in {item!r}")
        cursor = updated
        for part in parts[:-1]:
            next_val = cursor.get(part)
            if next_val is None:
                next_val = {}
                cursor[part] = next_val
            elif not isinstance(next_val, dict):
                raise ValueError(f"Cannot traverse non-mapping key {part!r} in override {item!r}")
            cursor = next_val
        cursor[parts[-1]] = _parse_override_value(raw_value)
    return updated


@dataclass
class ExperimentConfig:
    """Master configuration consumed by training, evaluation, benchmarking and inference."""

    experiment_id: str = "exp_default"
    run_name: str = "default"
    seed: int = 42
    device: str = "auto"
    output_dir: str = "outputs/default"
    tags: tuple[str, ...] = ()
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if not isinstance(self.run_name, str) or not self.run_name.strip():
            raise ValueError("run_name must be a non-empty string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty string")
        self.tags = tuple(str(tag) for tag in self.tags)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        return _from_dict(cls, data)

    def resolve_device(self) -> str:
        """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
        if self.device.strip().lower() != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


def load_experiment_config(
    path: str | Path,
    *,
    overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML or JSON and apply optional CLI overrides."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level config in {config_path} must be a mapping")
    if overrides:
        raw = apply_overrides(raw, overrides)
    return ExperimentConfig.from_dict(raw)


def save_experiment_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Save a resolved ExperimentConfig to JSON or YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.to_dict()
    if out_path.suffix.lower() == ".json":
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


__all__ = [
    "BenchmarkConfig",
    "CheckpointConfig",
    "DataConfig",
    "EarlyStoppingConfig",
    "EvalConfig",
    "ExperimentConfig",
    "LoaderConfig",
    "LoggingConfig",
    "ModelConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "TrainingConfig",
    "apply_overrides",
    "load_experiment_config",
    "save_experiment_config",
]
