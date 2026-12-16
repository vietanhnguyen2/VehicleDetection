"""Integration tests for local RetinaNet training, prediction and resume."""

from pathlib import Path

import pytest
import torch

from src.config import ModelConfig, OptimizerConfig
from src.detectors import build_detector
from src.models.retinanet import RetinaNet
from src.training import build_training


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def model_config(**kwargs):
    defaults = {"min_size": 48, "max_size": 80}
    defaults.update(kwargs)
    return ModelConfig(
        architecture="retinanet",
        variant="resnet50_fpn",
        pretrained=False,
        pretrained_backbone=False,
        detections_per_img=10,
        nms_thresh=0.5,
        **defaults,
    )


def _targets():
    return [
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


@pytest.mark.parametrize("box_loss", ["smooth_l1", "giou"])
def test_retinanet_trains_on_canonical_images_and_empty_targets(box_loss):
    model = build_detector(model_config(extra={"box_loss": box_loss})).train()
    assert isinstance(model.network, RetinaNet)
    images = [torch.rand(3, 48, 64), torch.rand(3, 64, 40)]
    targets = _targets()
    original = targets[0]["boxes"].clone()
    parameter = model.network.head.box_deltas.weight
    previous = parameter.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    output = model.compute_loss(images, targets)
    assert set(output.losses) == {"classification", "regression"}
    assert torch.isfinite(output.total_loss)
    assert output.losses["regression"] > 0
    output.total_loss.backward()
    optimizer.step()
    assert not torch.equal(parameter.detach(), previous)
    torch.testing.assert_close(targets[0]["boxes"], original)


def test_prediction_returns_original_coordinates_and_restores_modes():
    model = build_detector(model_config()).train()
    modes = [module.training for module in model.modules()]
    images = [torch.rand(3, 48, 64), torch.rand(3, 96, 60)]
    predictions = model.predict(images, score_thresh=0.0)
    assert modes == [module.training for module in model.modules()]
    for image, prediction in zip(images, predictions):
        height, width = image.shape[-2:]
        assert 0 < len(prediction.boxes) <= 10
        assert not prediction.boxes.requires_grad
        assert (prediction.boxes[:, 0::2] >= 0).all() and (prediction.boxes[:, 0::2] <= width).all()
        assert (prediction.boxes[:, 1::2] >= 0).all() and (prediction.boxes[:, 1::2] <= height).all()
        assert ((prediction.labels >= 0) & (prediction.labels < 4)).all()
    assert len(model.predict(images[:1], score_thresh=1.0)[0].boxes) == 0


def test_freeze_backbone_bn_and_stages():
    model = build_detector(
        model_config(trainable_backbone_layers=3, extra={"freeze_backbone_bn": True})
    ).train()
    backbone = model.network.backbone
    assert not backbone.conv1.weight.requires_grad
    assert not backbone.layer1[0].conv1.weight.requires_grad
    assert backbone.layer2[0].conv1.weight.requires_grad
    bn = backbone.layer3[0].bn1
    mean_before = bn.running_mean.clone()
    optimizer = torch.optim.SGD(model.get_param_groups(OptimizerConfig(name="sgd", lr=0.01)))
    model.compute_loss([torch.rand(3, 48, 64)], _targets()[:1]).total_loss.backward()
    optimizer.step()
    assert not bn.training and not bn.weight.requires_grad
    torch.testing.assert_close(bn.running_mean, mean_before)


def test_anchor_options_change_head_width():
    model = build_detector(
        model_config(extra={"anchor_aspect_ratios": [1.0], "anchor_scales_per_octave": 2})
    )
    assert model.anchor_generator.num_anchors_per_location == 2
    assert model.network.head.cls_logits.out_channels == 2 * 4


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
    resumed = build_training(smoke_config)
    resumed.resume(checkpoint)
    assert resumed.global_step == 1
    torch.testing.assert_close(
        resumed.model.network.head.cls_logits.weight, trainer.model.network.head.cls_logits.weight
    )
    resumed.train(max_iterations=2)
    assert resumed.global_step == 2


def test_retinanet_rejects_library_detector_pretraining_and_variants():
    config = model_config()
    config.pretrained = True
    with pytest.raises(ValueError, match="RetinaNet.*pretrained"):
        build_detector(config)
    config = model_config()
    config.variant = "resnet101_fpn"
    with pytest.raises(ValueError, match="resnet50_fpn"):
        build_detector(config)


def test_retinanet_predictor_and_cli_resume_skip_imagenet_download(smoke_config, monkeypatch):
    from src.cli import train as cli_train
    from src.config import save_experiment_config
    from src.inference import DetectorPredictor
    from src.models.backbones.resnet50 import ResNet50
    from src.training.checkpointing import save_weights

    smoke_config.model = model_config(score_thresh=1.0)
    smoke_config.training.max_iterations = 1
    smoke_config.training.validation_interval = 0
    smoke_config.training.checkpoint.interval = 1
    smoke_config.training.logging.timing_iters = 1
    smoke_config.training.logging.plot_file = None
    smoke_config.data.image_size = (64, 96)
    smoke_config.data.num_train_samples = 2
    smoke_config.data.num_val_samples = 1
    smoke_config.loader.train_batch_size = 2
    smoke_config.loader.eval_batch_size = 1
    smoke_config.evaluation.backend = "simple"

    trainer = build_training(smoke_config)
    trainer.train()
    weights_path = save_weights(trainer.model, Path(smoke_config.output_dir) / "weights.pth")
    checkpoint_path = Path(smoke_config.output_dir) / "checkpoints/last_checkpoint.pth"

    def refuse_download(*args, **kwargs):
        raise AssertionError("Loading local weights or resuming must not download ImageNet weights")

    monkeypatch.setattr(ResNet50, "load_pretrained", refuse_download)

    smoke_config.model.pretrained = True
    smoke_config.model.pretrained_backbone = True
    predictor = DetectorPredictor.from_config(smoke_config, weights_path=weights_path)
    assert smoke_config.model.pretrained and smoke_config.model.pretrained_backbone
    torch.testing.assert_close(
        predictor.model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0
    )

    smoke_config.model.pretrained = False
    cfg_path = save_experiment_config(
        smoke_config, Path(smoke_config.output_dir) / "resume_config.yaml"
    )
    assert (
        cli_train.main(
            [
                "--config",
                str(cfg_path),
                "--resume",
                str(checkpoint_path),
                "--max-iterations",
                "2",
            ]
        )
        == 0
    )
