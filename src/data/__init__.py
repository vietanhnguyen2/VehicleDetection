"""Canonical data contracts, batching helpers, resumable sampler, and dataset registry."""

from src.data.collate import batch_images, detection_collate
from src.data.contracts import (
    DetectionPrediction,
    ModelProfile,
    TargetDict,
    TrainStepOutput,
    move_targets_to_device,
    validate_images,
    validate_targets,
)
from src.data.dummy import DummyDetectionDataset, build_dummy_loaders
from src.data.registry import DATASET_REGISTRY, DataLoaderBundle, build_dataloaders
from src.data.sampler import ResumableBatchSampler
from src.data.soict import (
    DEFAULT_SOICT_CLASS_NAMES,
    SOICTDataset,
    build_soict_loaders,
    resolve_soict_root,
)
from src.data.ua_detrac import UADetracDataset, build_ua_detrac_loaders

__all__ = [
    "DATASET_REGISTRY",
    "DEFAULT_SOICT_CLASS_NAMES",
    "DataLoaderBundle",
    "DetectionPrediction",
    "DummyDetectionDataset",
    "ModelProfile",
    "ResumableBatchSampler",
    "SOICTDataset",
    "TargetDict",
    "TrainStepOutput",
    "UADetracDataset",
    "batch_images",
    "build_dataloaders",
    "build_dummy_loaders",
    "build_soict_loaders",
    "build_ua_detrac_loaders",
    "detection_collate",
    "move_targets_to_device",
    "resolve_soict_root",
    "validate_images",
    "validate_targets",
]
