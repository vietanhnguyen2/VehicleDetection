"""Backbones and feature pyramids shared by detector architectures."""

from src.models.backbones.fpn import FPN
from src.models.backbones.resnet50 import ResNet50

__all__ = ["FPN", "ResNet50"]
