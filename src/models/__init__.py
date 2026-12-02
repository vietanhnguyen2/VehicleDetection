"""Multi-model detector adapters and registry.

Importing this package registers all built-in architectures:
  - `dummy`       : tiny pure-PyTorch detector for zero-download smoke tests
  - `faster_rcnn` : Torchvision Faster R-CNN (R50-FPN / R50-FPN-v2 / MobileNetV3-FPN)
  - `fcos`        : Torchvision FCOS (R50-FPN)
  - `detr`        : HuggingFace DETR / Deformable DETR / RT-DETR
  - `yolo`        : Ultralytics YOLOv8 / YOLO11

To add a new model or ablation variant, implement `BaseDetectorAdapter`, decorate
with `@register_detector("<name>")`, and import its module here.
"""

from src.models import detr as _detr  # noqa: F401
from src.models import dummy as _dummy  # noqa: F401
from src.models import faster_rcnn as _faster_rcnn  # noqa: F401
from src.models import fcos as _fcos  # noqa: F401
from src.models import yolo as _yolo  # noqa: F401
from src.models.base import BaseDetectorAdapter
from src.models.detr import DETRAdapter
from src.models.dummy import DummyDetectorAdapter
from src.models.faster_rcnn import FasterRCNNAdapter
from src.models.fcos import FCOSAdapter
from src.models.registry import MODEL_REGISTRY, ModelRegistry, build_detector, register_detector
from src.models.torchvision_base import TorchvisionDetectionAdapter
from src.models.yolo import YOLOAdapter

__all__ = [
    "BaseDetectorAdapter",
    "DETRAdapter",
    "DummyDetectorAdapter",
    "FCOSAdapter",
    "FasterRCNNAdapter",
    "MODEL_REGISTRY",
    "ModelRegistry",
    "TorchvisionDetectionAdapter",
    "YOLOAdapter",
    "build_detector",
    "register_detector",
]
