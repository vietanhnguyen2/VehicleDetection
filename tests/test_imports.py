"""Check package entrypoints in fresh processes to catch circular imports."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "first_module",
    [
        "src.detectors.local.fcos",
        "src.detectors.local.retinanet",
        "src.detectors.local.yolo26m",
        "src.training.fcos.loss",
        "src.training.retinanet.loss",
        "src.inference.fcos.postprocess",
        "src.inference.retinanet.postprocess",
    ],
)
def test_detector_registry_loads_after_each_entrypoint(first_module):
    code = """
import importlib
import sys
importlib.import_module(sys.argv[1])
from src.config import ModelConfig
from src.detectors import MODEL_REGISTRY, build_detector
assert {'dummy', 'faster_rcnn', 'fcos', 'retinanet', 'detr', 'yolo', 'yolo26m'} <= set(MODEL_REGISTRY.names())
model = build_detector(ModelConfig(architecture='dummy', pretrained=False))
assert model.model_info().total_params > 0
"""
    result = subprocess.run(
        [sys.executable, "-c", code, first_module],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
