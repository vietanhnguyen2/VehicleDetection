"""Faster R-CNN architecture: ResNet-50 + FPN P2-P6, RPN head and RoI box head."""

from src.models.faster_rcnn.faster_rcnn import STRIDES, FasterRCNN

__all__ = ["STRIDES", "FasterRCNN"]
