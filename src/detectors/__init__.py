"""Detector adapters and the model registry.

Layout:
  - `base.py`, `registry.py`: the shared detector contract and `build_detector`.
  - `dummy.py`: tiny pure-PyTorch detector for zero-download smoke tests.
  - `local/`: from-scratch detectors used in experiments (Faster R-CNN, FCOS, RetinaNet, DETR, YOLO26m)
    and their shared ResNet50 bases.
  - `reference/`: library-backed adapters kept for comparison (Torchvision Faster R-CNN,
    Hugging Face DETR family, Ultralytics YOLO).

Importing this package registers every built-in architecture:
  - `dummy`       : smoke-test detector
  - `faster_rcnn` : local Faster R-CNN (`resnet50_fpn_local`, `resnet50_fpn_gn_scratch`);
                    other variants load Torchvision Faster R-CNN (R50-FPN / v2 / MobileNetV3-FPN)
  - `fcos`        : local FCOS (R50-FPN)
  - `retinanet`   : local RetinaNet (R50-FPN)
  - `detr`        : local DETR (R50 / R50-DC5); other variants load Hugging Face checkpoints
  - `yolo`        : Ultralytics YOLOv8 / YOLO11
  - `yolo26m`     : local YOLO26m (MuSGD / ProgLoss, O2O inference)

To add a model, implement `BaseDetectorAdapter` in `local/`, decorate it with
`@register_detector("<name>")` and import its module here.
"""

from src.detectors.base import BaseDetectorAdapter
from src.detectors.dummy import DummyDetectorAdapter
from src.detectors.local.detr import DETRDetector
from src.detectors.local.faster_rcnn import FasterRCNNDetector
from src.detectors.local.fcos import FCOSDetector
from src.detectors.local.resnet import ResNetBackboneDetector, ResNetFPNDetector
from src.detectors.local.retinanet import RetinaNetDetector
from src.detectors.local.yolo26m import YOLO26mAdapter
from src.detectors.reference.detr_hf import DETRAdapter
from src.detectors.reference.faster_rcnn import FasterRCNNAdapter
from src.detectors.reference.torchvision_base import TorchvisionDetectionAdapter
from src.detectors.reference.yolo import YOLOAdapter
from src.detectors.registry import MODEL_REGISTRY, ModelRegistry, build_detector, register_detector

__all__ = [
    "BaseDetectorAdapter",
    "DETRAdapter",
    "DETRDetector",
    "DummyDetectorAdapter",
    "FCOSDetector",
    "FasterRCNNAdapter",
    "FasterRCNNDetector",
    "MODEL_REGISTRY",
    "ModelRegistry",
    "ResNetBackboneDetector",
    "ResNetFPNDetector",
    "RetinaNetDetector",
    "TorchvisionDetectionAdapter",
    "YOLO26mAdapter",
    "YOLOAdapter",
    "build_detector",
    "register_detector",
]
