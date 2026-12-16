"""Tests for the reused FCOS architecture, without detection losses or decoding."""

from __future__ import annotations

import pytest
import torch

from src.models.backbones.resnet50 import ResNet50
from src.models.fcos import FCOS
from src.models.fcos.head import FCOSHead


@pytest.fixture(autouse=True)
def single_cpu_thread():
    """Keep small CPU convolutions fast and restore the previous setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "image_size,feature_sizes",
    [
        ((64, 96), ((8, 12), (4, 6), (2, 3))),
        ((65, 97), ((9, 13), (5, 7), (3, 4))),
    ],
)
def test_backbone_returns_c3_c4_c5(image_size, feature_sizes):
    backbone = ResNet50().eval()
    with torch.no_grad():
        features = backbone(torch.randn(1, 3, *image_size))

    assert tuple(features) == ("c3", "c4", "c5")
    for feature, channels, size in zip(features.values(), (512, 1024, 2048), feature_sizes):
        assert feature.shape == (1, channels, *size)
        assert torch.isfinite(feature).all()


@pytest.mark.parametrize(
    "num_classes,image_size,feature_sizes",
    [
        (4, (64, 96), ((8, 12), (4, 6), (2, 3), (1, 2), (1, 1))),
        (2, (65, 97), ((9, 13), (5, 7), (3, 4), (2, 2), (1, 1))),
    ],
)
def test_fcos_returns_raw_predictions_on_five_levels(num_classes, image_size, feature_sizes):
    model = FCOS(num_classes=num_classes).eval()
    with torch.no_grad():
        predictions, features = model(torch.randn(1, 3, *image_size))

    names = ("p3", "p4", "p5", "p6", "p7")
    assert tuple(features) == names
    for feature, size in zip(features.values(), feature_sizes):
        assert feature.shape == (1, 256, *size)

    assert len(predictions) == 3
    for branch, channels in zip(predictions, (num_classes, 4, 1)):
        assert tuple(branch) == names
        for name, size in zip(names, feature_sizes):
            assert branch[name].shape == (1, channels, *size)
            assert torch.isfinite(branch[name]).all()

    assert all((distances > 0).all() for distances in predictions[1].values())


def test_head_initial_prior_and_pixel_distances():
    head = FCOSHead(num_classes=4, prior_probability=0.02)
    features = {name: torch.zeros(1, 256, 1, 1) for name in ("p3", "p4", "p5", "p6", "p7")}
    with torch.no_grad():
        classification, regression, centerness = head(features)

    for name in features:
        torch.testing.assert_close(classification[name].sigmoid(), torch.full((1, 4, 1, 1), 0.02))
        torch.testing.assert_close(regression[name], torch.ones(1, 4, 1, 1))
        torch.testing.assert_close(centerness[name], torch.zeros(1, 1, 1, 1))


def test_backward_updates_backbone_pyramid_and_all_head_branches():
    torch.manual_seed(17)
    model = FCOS(num_classes=4).train()
    tracked = (
        model.backbone.conv1.weight,
        model.fpn.lateral_convs["c3"].weight,
        model.head.cls_logits.bias,
        model.head.box_pred.bias,
        model.head.centerness.bias,
        model.head.scales,
    )
    before = [parameter.detach().clone() for parameter in tracked]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    predictions, _ = model(torch.randn(2, 3, 64, 96))

    # This scalar checks gradient flow, not the FCOS training loss.
    objective = sum(tensor.mean() for branch in predictions for tensor in branch.values())
    objective.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    optimizer.step()
    for parameter, previous in zip(tracked, before):
        assert torch.isfinite(parameter).all()
        assert not torch.equal(parameter.detach(), previous)


def test_imagenet_weights_load_into_local_backbone_without_download(monkeypatch):
    from torchvision.models import ResNet50_Weights, resnet50

    reference = resnet50(weights=None).eval()
    checkpoint = reference.state_dict()
    monkeypatch.setattr(ResNet50_Weights, "get_state_dict", lambda *args, **kwargs: checkpoint.copy())
    backbone = ResNet50(pretrained=True).eval()

    image = torch.randn(1, 3, 65, 97)
    with torch.no_grad():
        actual = backbone(image)
        x = reference.maxpool(reference.relu(reference.bn1(reference.conv1(image))))
        x = reference.layer1(x)
        for name, layer in (("c3", reference.layer2), ("c4", reference.layer3), ("c5", reference.layer4)):
            x = layer(x)
            torch.testing.assert_close(actual[name], x, rtol=0, atol=0)

    assert all(parameter.requires_grad for parameter in backbone.parameters())


@pytest.mark.parametrize("num_classes", [0, -1])
def test_head_rejects_invalid_class_count(num_classes):
    with pytest.raises(ValueError, match="num_classes"):
        FCOSHead(num_classes=num_classes)
