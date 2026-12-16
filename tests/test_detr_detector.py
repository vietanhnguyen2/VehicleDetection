"""Integration tests for the local DETR detector with the shared config and predictor."""

from __future__ import annotations

import pytest
import torch

from src.config import load_experiment_config
from src.detectors import DETRAdapter, DETRDetector, build_detector
from src.inference.predictor import DetectorPredictor
from src.models.backbones.resnet50 import ResNet50
from src.training import save_weights

SMALL_DETR = [
    "model.pretrained_backbone=false",
    "model.min_size=48", "model.max_size=96", "model.extra.hidden_dim=32",
    "model.extra.num_heads=4", "model.extra.encoder_layers=1",
    "model.extra.decoder_layers=2", "model.extra.feedforward_dim=64",
    "model.extra.num_queries=8",
]


def _config(*overrides: str, path: str = "configs/experiments/detr_r50.yaml"):
    return load_experiment_config(path, overrides=[*SMALL_DETR, *overrides])


def test_config_builds_local_detr_and_produces_gradients_and_original_coordinates() -> None:
    model = build_detector(_config("model.trainable_backbone_layers=0").model)
    assert isinstance(model, DETRDetector)
    images = [torch.rand(3, 48, 96), torch.rand(3, 64, 48)]
    targets = [
        {"boxes": torch.tensor([[4.0, 8.0, 35.0, 24.0]]), "labels": torch.tensor([0]),
         "image_id": 1, "original_size": (48, 96)},
        {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.long),
         "image_id": 2, "original_size": (64, 48)},
    ]

    loss = model.compute_loss(images, targets)
    assert torch.isfinite(loss.total_loss)
    assert set(loss.losses) == {
        "classification", "box_l1", "box_giou", "classification_aux_0", "box_l1_aux_0",
        "box_giou_aux_0",
    }
    loss.total_loss.backward()
    assert model.network.decoder[0].self_attention.in_proj_weight.grad is not None
    assert all(parameter.grad is None for parameter in model.network.backbone.parameters())

    predictions = model.predict(images, score_thresh=0.0)
    assert len(predictions) == 2
    for prediction, image in zip(predictions, images):
        assert prediction.boxes.shape == (8, 4)
        height, width = image.shape[-2:]
        assert (prediction.boxes >= 0).all()
        assert (prediction.boxes[:, 0::2] <= width).all()
        assert (prediction.boxes[:, 1::2] <= height).all()
        assert (prediction.labels < 4).all()
    assert model.network.training and not model.network.backbone.bn1.training


def test_backbone_freezing_follows_trainable_layers_and_keeps_batchnorm_frozen() -> None:
    model = build_detector(_config().model)  # trainable_backbone_layers=3 in the preset
    backbone = model.network.backbone
    for stage in (backbone.conv1, backbone.layer1):
        assert not any(p.requires_grad for p in stage.parameters())
    for stage in (backbone.layer2, backbone.layer3, backbone.layer4):
        assert all(p.requires_grad for p in stage[0].conv1.parameters())
    assert not any(
        p.requires_grad
        for module in backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)
        for p in module.parameters()
    )
    model.train()
    assert not any(
        module.training for module in backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)
    )


def test_dc5_variant_keeps_c5_at_stride_16() -> None:
    model = build_detector(_config("model.variant=resnet50_dc5").model)
    features = model.network.backbone(torch.rand(1, 3, 64, 96))["c5"]
    assert features.shape[-2:] == (4, 6)


def test_local_detr_rejects_detector_pretraining_and_routes_other_variants_to_hf() -> None:
    with pytest.raises(ValueError, match="pretrained"):
        build_detector(_config("model.pretrained=true").model)
    with pytest.raises(ValueError, match="variants"):
        DETRDetector(_config("model.variant=facebook/detr-resnet-50").model)
    assert issubclass(DETRAdapter, torch.nn.Module)


def test_soict_config_builds_and_predictor_restores_weights_without_imagenet(
    tmp_path, monkeypatch,
) -> None:
    path = "configs/experiments/detr_r50_soict.yaml"
    config = _config(path=path)
    assert config.data.dataset == "soict"
    assert tuple(config.model.class_names) == ("car", "motorbike", "tourist bus", "truck")
    model = build_detector(config.model)
    weights = tmp_path / "weights.pth"
    save_weights(model, weights)

    def fail_download(*args, **kwargs):
        raise AssertionError("restoring local weights must not load ImageNet weights")

    monkeypatch.setattr(ResNet50, "load_pretrained", fail_download)
    config = _config("model.pretrained_backbone=true", path=path)
    predictor = DetectorPredictor.from_config(config, weights_path=weights, device="cpu")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(predictor.model.state_dict()[name], value)
