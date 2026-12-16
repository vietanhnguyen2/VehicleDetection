"""Regression checks for the local two-stage detector and its notebooks."""

import ast
import json
from pathlib import Path

import pytest
import torch

from scripts.build_kaggle_notebook import NOTEBOOK_SPECS, build_notebook
from src.config import load_experiment_config
from src.config.model import ModelConfig
from src.detectors import build_detector
from src.models.faster_rcnn.geometry import ROI_WEIGHTS, decode_boxes, encode_boxes, match_boxes

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset", ["ua_detrac", "soict"])
def test_generated_notebook_follows_the_template(dataset):
    """Verify the shared workflow and the per-dataset Faster R-CNN settings."""
    spec_key = f"faster_rcnn_{dataset}"
    nb = build_notebook(ROOT, model=spec_key)
    path = ROOT / "notebooks" / NOTEBOOK_SPECS[spec_key].notebook_name
    assert json.loads(path.read_text(encoding="utf-8")) == nb
    template_cells = build_notebook(ROOT, model="fcos")["cells"]
    assert [cell["id"] for cell in nb["cells"]] == [cell["id"] for cell in template_cells]
    modules = {}
    settings = {}
    manifest = nb["metadata"]["vd_source_manifest"]
    shared_roles = {"dependencies", "source", "module_setup", "train", "curves", "eval", "infer", "artifacts"}
    for cell, template_cell in zip(nb["cells"], template_cells):
        role = cell["metadata"]["vd_role"]
        if role in shared_roles:
            assert cell == template_cell
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        if role == "source":
            header, source = source.split("\n", 1)
            name = cell["metadata"]["vd_module"]
            assert header == f"%%vd_module {name}"
            modules[name] = source
        elif role == "settings":
            settings = ast.literal_eval(ast.parse(source).body[0].value)
        compile(source, cell["id"], "exec")

    recipe = load_experiment_config(
        ROOT / "configs/experiments" / f"faster_rcnn_r50_fpn_imagenet_{dataset}.yaml"
    )
    assert settings["dataset"] == dataset
    assert settings["pretrained_backbone"] == recipe.model.pretrained_backbone is True
    assert settings["trainable_backbone_layers"] == recipe.model.trainable_backbone_layers == 3
    assert settings["freeze_backbone_bn"] == recipe.model.extra["freeze_backbone_bn"] is True
    assert settings["max_iterations"] == recipe.training.max_iterations
    assert settings["train_batch_size"] == recipe.loader.train_batch_size == 4
    assert settings["test_stride"] == recipe.data.test_stride
    assert modules.keys() == {name for name, item in manifest.items() if item["path"] is not None}
    for name, source in modules.items():
        assert source == (ROOT / manifest[name]["path"]).read_text(encoding="utf-8")


def test_box_coder_and_low_quality_anchor_matching():
    anchors = torch.tensor([[0.0, 0.0, 10.0, 10.0], [30.0, 30.0, 40.0, 40.0]])
    target = torch.tensor([[2.0, 1.0, 9.0, 8.0]])
    offset = encode_boxes(anchors[:1], target, ROI_WEIGHTS)
    torch.testing.assert_close(decode_boxes(anchors[:1], offset, ROI_WEIGHTS), target)
    matches, labels = match_boxes(
        anchors, target, foreground_iou=0.7, background_iou=0.3, keep_best=True
    )
    assert matches.tolist() == [0, 0]
    assert labels.tolist() == [1, 0]


def test_detector_backpropagates_with_empty_targets_and_restores_image_coordinates():
    pytest.importorskip("torchvision")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = build_detector(ModelConfig(
            architecture="faster_rcnn", variant="resnet50_fpn_local",
            pretrained=False, pretrained_backbone=False, trainable_backbone_layers=3,
            extra={"freeze_backbone_bn": True}, min_size=64, max_size=96,
        ))
        images = [torch.rand(3, 40, 60), torch.rand(3, 52, 46)]
        targets = [
            dict(boxes=torch.tensor([[5.0, 5.0, 35.0, 38.0]]), labels=torch.tensor([3]),
                 image_id=0, original_size=(40, 60)),
            dict(boxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.int64),
                 image_id=1, original_size=(52, 46)),
        ]
        backbone = model.network.backbone
        assert not backbone.conv1.weight.requires_grad
        assert not backbone.layer1[0].conv1.weight.requires_grad
        batch_norms = [layer for layer in backbone.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
        assert batch_norms
        assert all(not layer.training and not layer.weight.requires_grad for layer in batch_norms)
        step = model.compute_loss(images, targets)
        assert set(step.losses) == {"loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"}
        assert all(torch.isfinite(loss) for loss in step.losses.values())
        step.total_loss.backward()
        assert backbone.conv1.weight.grad is None
        grad = backbone.layer2[0].conv1.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.ne(0).any()
        for image, prediction in zip(images, model.predict(images, score_thresh=0.0)):
            height, width = image.shape[-2:]
            assert len(prediction.boxes) > 0
            assert (prediction.boxes >= 0).all()
            assert (prediction.boxes[:, 0::2] <= width).all()
            assert (prediction.boxes[:, 1::2] <= height).all()
            assert (prediction.labels < 4).all() and (prediction.labels >= 0).all()
    finally:
        torch.set_num_threads(threads)
