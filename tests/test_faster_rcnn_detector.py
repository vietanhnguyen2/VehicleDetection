"""Integration tests for the local Faster R-CNN detector with the shared config and predictor."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import load_experiment_config
from src.detectors import FasterRCNNAdapter, FasterRCNNDetector, build_detector
from src.inference.predictor import DetectorPredictor
from src.models.backbones.resnet50 import ResNet50
from src.training import save_weights

ROOT = Path(__file__).resolve().parents[1]
UA_DETRAC = ROOT / "configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml"
SOICT = ROOT / "configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml"


def _config(*overrides: str, path: Path = UA_DETRAC):
    items = ["model.pretrained_backbone=false", "model.min_size=128", "model.max_size=224", *overrides]
    return load_experiment_config(path, overrides=items)


def _batch():
    images = [torch.rand(3, 120, 200), torch.rand(3, 128, 160)]
    targets = [
        {"boxes": torch.tensor([[10.0, 20.0, 80.0, 90.0], [100.0, 30.0, 180.0, 110.0]]),
         "labels": torch.tensor([0, 2]), "image_id": 0, "original_size": (120, 200)},
        {"boxes": torch.tensor([[5.0, 5.0, 60.0, 70.0]]),
         "labels": torch.tensor([1]), "image_id": 1, "original_size": (128, 160)},
    ]
    return images, targets


def test_registry_builds_local_variants_and_torchvision_for_others() -> None:
    model = build_detector(_config().model)
    assert isinstance(model, FasterRCNNDetector)
    keys = model.state_dict().keys()
    assert any(key.startswith("network.rpn.") for key in keys)
    assert any(key.startswith("network.roi_head.") for key in keys)
    assert issubclass(FasterRCNNAdapter, torch.nn.Module)


def test_train_step_and_predict_contract() -> None:
    torch.manual_seed(0)
    model = build_detector(_config().model)
    images, targets = _batch()
    model.train()
    output = model.compute_loss(images, targets)
    assert set(output.losses) == {"loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"}
    assert torch.isfinite(output.total_loss)
    output.total_loss.backward()

    predictions = model.predict(images, score_thresh=0.0)
    assert model.training and not model.network.backbone.layer1.training
    assert len(predictions) == 2
    for prediction, image in zip(predictions, images):
        height, width = image.shape[-2:]
        assert len(prediction.boxes) == len(prediction.scores) == len(prediction.labels)
        if len(prediction.boxes):
            assert prediction.boxes[:, 2].max() <= width + 1e-3
            assert prediction.boxes[:, 3].max() <= height + 1e-3
            assert prediction.labels.max() < 4
    proposals = model.propose(images)
    assert all(len(boxes) and (boxes[:, 2] <= image.shape[-1] + 1e-3).all()
               for boxes, image in zip(proposals, images))


def test_backbone_freezes_early_stages_and_batchnorm() -> None:
    model = build_detector(_config().model)
    backbone = model.network.backbone
    assert not any(p.requires_grad for p in backbone.conv1.parameters())
    assert not any(p.requires_grad for p in backbone.layer1.parameters())
    assert all(p.requires_grad for p in backbone.layer4[0].conv1.parameters())
    model.train()
    assert not backbone.layer1.training
    assert not backbone.layer4[0].bn1.training


def test_scratch_variant_uses_group_norm_and_trains_the_whole_backbone() -> None:
    model = build_detector(_config(
        "model.variant=resnet50_fpn_gn_scratch", "model.trainable_backbone_layers=5",
    ).model)
    backbone = model.network.backbone
    assert all(p.requires_grad for p in backbone.parameters())
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in backbone.modules())
    with pytest.raises(ValueError, match="scratch"):
        build_detector(_config("model.variant=resnet50_fpn_gn_scratch").model)


def test_rejects_detector_pretraining_and_unknown_anchor_presets() -> None:
    with pytest.raises(ValueError, match="pretrained"):
        build_detector(_config("model.pretrained=true").model)
    with pytest.raises(ValueError, match="anchor_preset"):
        build_detector(_config("model.extra.anchor_preset=tiny").model)


def test_soict_config_and_predictor_restore_weights_without_imagenet(tmp_path, monkeypatch) -> None:
    config = _config(path=SOICT)
    assert config.data.dataset == "soict"
    assert tuple(config.model.class_names) == ("car", "motorbike", "tourist bus", "truck")
    model = build_detector(config.model)
    weights = tmp_path / "weights.pth"
    save_weights(model, weights)

    def fail_download(*args, **kwargs):
        raise AssertionError("restoring local weights must not load ImageNet weights")

    monkeypatch.setattr(ResNet50, "load_pretrained", fail_download)
    predictor = DetectorPredictor.from_config(
        _config("model.pretrained_backbone=true", path=SOICT), weights_path=weights, device="cpu",
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(predictor.model.state_dict()[name], value)
