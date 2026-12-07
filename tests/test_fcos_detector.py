"""Integration tests for local FCOS training, prediction and resume."""

from pathlib import Path

import pytest
import torch

from src.config import ModelConfig
from src.detectors import build_detector
from src.models.fcos import FCOS
from src.training import build_training


@pytest.fixture(autouse=True)
def single_cpu_thread():
    """Keep small CPU tensors fast and restore the previous setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def model_config(**kwargs):
    """Use small images and random weights for offline integration tests."""
    defaults = {
        "min_size": 48,
        "max_size": 80,
    }
    defaults.update(kwargs)
    return ModelConfig(
        architecture="fcos",
        variant="resnet50_fpn",
        pretrained=False,
        pretrained_backbone=False,
        detections_per_img=10,
        **defaults,
    )


def test_fcos_trains_on_canonical_images_and_empty_targets():
    model = build_detector(model_config()).train()
    assert isinstance(model.network, FCOS)
    images = [torch.rand(3, 48, 64), torch.rand(3, 64, 40)]
    targets = [
        {
            "boxes": torch.tensor([[4.0, 4.0, 36.0, 36.0]]),
            "labels": torch.tensor([3]),
            "image_id": 1,
            "original_size": (48, 64),
        },
        {
            "boxes": torch.zeros(0, 4),
            "labels": torch.zeros(0, dtype=torch.int64),
            "image_id": 2,
            "original_size": (64, 40),
        },
    ]
    original = targets[0]["boxes"].clone()
    parameter = model.network.backbone.conv1.weight
    previous = parameter.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    output = model.compute_loss(images, targets)
    assert set(output.losses) == {"classification", "regression", "centerness"}
    assert torch.isfinite(output.total_loss)
    output.total_loss.backward()
    optimizer.step()
    assert not torch.equal(parameter.detach(), previous)
    torch.testing.assert_close(targets[0]["boxes"], original)


def test_prediction_returns_original_coordinates_and_restores_modes():
    model = build_detector(model_config()).train()
    model.network.backbone.bn1.eval()
    modes = [module.training for module in model.modules()]
    images = [torch.rand(3, 48, 64), torch.rand(3, 64, 40)]
    predictions = model.predict(images, score_thresh=0.0)
    assert modes == [module.training for module in model.modules()]
    assert len(predictions) == 2
    for image, prediction in zip(images, predictions):
        height, width = image.shape[-2:]
        assert 0 < len(prediction.boxes) <= 10
        assert not prediction.boxes.requires_grad
        assert (prediction.boxes[:, 0::2] >= 0).all() and (prediction.boxes[:, 0::2] <= width).all()
        assert (prediction.boxes[:, 1::2] >= 0).all() and (
            prediction.boxes[:, 1::2] <= height
        ).all()
        assert ((prediction.labels >= 0) & (prediction.labels < 4)).all()
    assert len(model.predict(images[:1], score_thresh=1.0)[0].boxes) == 0


def test_frozen_backbone_stages_keep_batch_norm_statistics_fixed():
    model = build_detector(model_config(trainable_backbone_layers=3)).train()
    assert not model.network.backbone.layer1.training
    assert not model.network.backbone.bn1.training
    assert model.network.backbone.layer2.training
    assert not model.network.backbone.conv1.weight.requires_grad
    assert model.network.backbone.layer2[0].conv1.weight.requires_grad


def test_freeze_backbone_bn_freezes_all_backbone_batch_norms_even_in_trainable_stages():
    model = build_detector(
        model_config(trainable_backbone_layers=3, extra={"freeze_backbone_bn": True})
    ).train()

    # Frozen stem/layer1 remain frozen, while layer2..4 convs stay trainable.
    assert not model.network.backbone.conv1.weight.requires_grad
    assert not model.network.backbone.layer1[0].conv1.weight.requires_grad
    assert model.network.backbone.layer2[0].conv1.weight.requires_grad
    assert model.network.backbone.layer4[0].conv1.weight.requires_grad

    # Every BatchNorm2d across the entire backbone (including layer2..4) must be frozen & eval.
    bn_modules = [
        module
        for module in model.network.backbone.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    assert len(bn_modules) > 0
    layer2_bn = model.network.backbone.layer2[0].bn1
    mean_before = layer2_bn.running_mean.detach().clone()
    var_before = layer2_bn.running_var.detach().clone()
    weight_before = layer2_bn.weight.detach().clone()
    for bn in bn_modules:
        assert not bn.training
        assert not bn.weight.requires_grad
        assert not bn.bias.requires_grad

    # Running a full training step + optimizer step must update layer2 conv, NOT layer2 BN.
    layer2_conv = model.network.backbone.layer2[0].conv1.weight
    conv_before = layer2_conv.detach().clone()
    from src.config import OptimizerConfig

    param_groups = model.get_param_groups(OptimizerConfig(name="sgd", lr=0.01))
    optimizer = torch.optim.SGD(param_groups, lr=0.01)
    images = [torch.rand(3, 48, 64)]
    targets = [
        {
            "boxes": torch.tensor([[8.0, 8.0, 40.0, 36.0]]),
            "labels": torch.tensor([1]),
            "image_id": 1,
            "original_size": (48, 64),
        }
    ]
    out = model.compute_loss(images, targets)
    out.total_loss.backward()
    optimizer.step()

    assert not torch.equal(layer2_conv.detach(), conv_before)
    torch.testing.assert_close(layer2_bn.running_mean, mean_before)
    torch.testing.assert_close(layer2_bn.running_var, var_before)
    torch.testing.assert_close(layer2_bn.weight, weight_before)

    # predict() must also preserve frozen BN eval mode afterward.
    model.predict(images, score_thresh=0.5)
    assert all(not bn.training for bn in bn_modules)
    assert model.network.backbone.layer2[0].conv1.training


def test_preprocessing_resizes_normalizes_once_and_pads():
    model = build_detector(model_config(min_size=32, max_size=48))
    captured = []
    handle = model.network.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    # Exact target size (32x48) keeps its shape without interpolation, then pads to 32x64.
    model.predict([torch.full((3, 32, 48), 0.5)], score_thresh=1.0)
    # Oversized 16:9 image (64x96) downscales keeping aspect ratio to 32x48, then pads to 32x64.
    model.predict([torch.full((3, 64, 96), 0.5)], score_thresh=1.0)
    handle.remove()
    assert captured[0].shape == (1, 3, 32, 64)
    assert captured[1].shape == (1, 3, 32, 64)
    torch.testing.assert_close(
        captured[0][0, :, 0, 0],
        torch.tensor(
            [
                (0.5 - 0.485) / 0.229,
                (0.5 - 0.456) / 0.224,
                (0.5 - 0.406) / 0.225,
            ]
        ),
    )


def test_oversized_image_predicts_in_original_coordinates_and_scales_targets_on_train():
    model = build_detector(model_config(min_size=32, max_size=64)).train()
    image = torch.rand(3, 96, 192)
    target = {
        "boxes": torch.tensor([[12.0, 12.0, 108.0, 84.0]]),
        "labels": torch.tensor([1]),
        "image_id": 1,
        "original_size": (96, 192),
    }
    original_boxes = target["boxes"].clone()
    batch, image_sizes, original_sizes, prepared_targets = model._prepare_images([image], [target])
    assert batch.shape == (1, 3, 32, 64)
    assert image_sizes == [(32, 64)]
    assert original_sizes == [(96, 192)]
    torch.testing.assert_close(prepared_targets[0]["boxes"], original_boxes / 3.0)
    torch.testing.assert_close(target["boxes"], original_boxes)

    prediction = model.predict([image], score_thresh=0.0)[0]
    assert len(prediction.boxes) > 0
    assert (prediction.boxes[:, 0::2] >= 0).all() and (prediction.boxes[:, 0::2] <= 192).all()
    assert (prediction.boxes[:, 1::2] >= 0).all() and (prediction.boxes[:, 1::2] <= 96).all()


def test_trainer_can_train_validate_checkpoint_and_resume(smoke_config):
    smoke_config.model = model_config(score_thresh=1.0)
    smoke_config.training.max_iterations = 1
    smoke_config.training.logging.timing_iters = 1
    smoke_config.data.image_size = (64, 96)
    smoke_config.data.num_train_samples = 2
    smoke_config.data.num_val_samples = 1
    smoke_config.loader.train_batch_size = 2
    smoke_config.loader.eval_batch_size = 1
    smoke_config.evaluation.backend = "simple"
    smoke_config.training.optimizer.name = "sgd"
    smoke_config.training.optimizer.lr = 0.001
    trainer = build_training(smoke_config)
    previous = trainer.model.network.head.cls_logits.weight.detach().clone()
    losses = trainer.train()
    assert trainer.global_step == 1
    assert len(trainer.validation_history) == 1
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    assert not torch.equal(previous, trainer.model.network.head.cls_logits.weight.detach())
    checkpoint = Path(smoke_config.output_dir) / "checkpoints/last_checkpoint.pth"
    assert checkpoint.is_file()
    resumed = build_training(smoke_config)
    resumed.resume(checkpoint)
    assert resumed.global_step == 1
    assert resumed.scheduler.last_epoch == trainer.scheduler.last_epoch
    parameter = next(iter(trainer.optimizer.state))
    resumed_parameter = next(iter(resumed.optimizer.state))
    torch.testing.assert_close(
        resumed.optimizer.state[resumed_parameter]["momentum_buffer"],
        trainer.optimizer.state[parameter]["momentum_buffer"],
    )
    torch.testing.assert_close(
        resumed.model.network.head.cls_logits.weight, trainer.model.network.head.cls_logits.weight
    )
    resumed.train(max_iterations=2)
    assert resumed.global_step == 2


def test_fcos_rejects_library_detector_pretraining():
    config = model_config()
    config.pretrained = True
    with pytest.raises(ValueError, match="pretrained"):
        build_detector(config)
