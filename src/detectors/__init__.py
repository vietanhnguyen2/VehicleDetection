"""Multi-model detector adapters and registry.

Importing this package registers all built-in architectures:
  - `dummy`       : tiny pure-PyTorch detector for zero-download smoke tests
  - `faster_rcnn` : Torchvision Faster R-CNN (R50-FPN / R50-FPN-v2 / MobileNetV3-FPN)
  - `fcos`        : local from-scratch FCOS (R50-FPN)
  - `retinanet`   : local from-scratch RetinaNet (R50-FPN)
  - `detr`        : local DETR (R50) and Hugging Face DETR-family references
  - `yolo`        : Ultralytics YOLOv8 / YOLO11
  - `yolo26m`     : local from-scratch YOLO26m (MuSGD / ProgLoss, O2O inference)

To add a new model or ablation variant, implement `BaseDetectorAdapter`, decorate
with `@register_detector("<name>")`, and import its module here.
"""

from src.detectors.base import BaseDetectorAdapter
from src.detectors.detr import DETRDetector
from src.detectors.detr_hf import DETRAdapter
from src.detectors.dummy import DummyDetectorAdapter
from src.detectors.faster_rcnn import FasterRCNNAdapter
from src.detectors.fcos import FCOSDetector
from src.detectors.registry import MODEL_REGISTRY, ModelRegistry, build_detector, register_detector
from src.detectors.resnet_backbone import ResNetBackboneDetector
from src.detectors.resnet_fpn import ResNetFPNDetector
from src.detectors.retinanet import RetinaNetDetector
from src.detectors.torchvision_base import TorchvisionDetectionAdapter
from src.detectors.yolo import YOLOAdapter
from src.detectors.yolo26m import YOLO26mAdapter

__all__ = [
    "BaseDetectorAdapter",
    "DETRAdapter",
    "DETRDetector",
    "DummyDetectorAdapter",
    "FCOSDetector",
    "FasterRCNNAdapter",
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
