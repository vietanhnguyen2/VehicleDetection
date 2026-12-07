from __future__ import annotations

import torch

from src.config import load_experiment_config
from src.detectors import DETRDetector, build_detector
from src.training.detr import DETRLoss, match_predictions


def test_detr_matching_and_loss_with_an_empty_image() -> None:
    boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2]], requires_grad=True)
    logits = torch.tensor([[5.0, 0.0, -5.0], [0.0, 5.0, -5.0]], requires_grad=True)
    target = {"boxes": boxes.detach().flip(0), "labels": torch.tensor([1, 0])}
    empty_target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}

    query_indices, target_indices = match_predictions(logits, boxes, target)
    assert query_indices.tolist() == [0, 1]
    assert target_indices.tolist() == [1, 0]

    prediction = {"logits": logits.expand(2, -1, -1), "boxes": boxes.expand(2, -1, -1)}
    criterion = DETRLoss(num_classes=2)
    loss = criterion(prediction, [], [target, empty_target])
    assert torch.isfinite(loss.total_loss)
    assert loss.losses["box_l1"].item() == 0
    assert loss.losses["box_giou"].item() < 1e-4
    loss.total_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    empty_prediction = {name: values[:1] for name, values in prediction.items()}
    empty_loss = criterion(empty_prediction, [], [empty_target])
    assert torch.isfinite(empty_loss.total_loss)
    assert empty_loss.losses["box_l1"].item() == empty_loss.losses["box_giou"].item() == 0


def test_config_builds_local_detr_and_produces_gradients_and_original_coordinates() -> None:
    config = load_experiment_config("configs/experiments/detr_r50.yaml", overrides=[
        "model.pretrained_backbone=false", "model.trainable_backbone_layers=0",
        "model.min_size=48", "model.max_size=96", "model.extra.hidden_dim=32",
        "model.extra.num_heads=4", "model.extra.encoder_layers=1",
        "model.extra.decoder_layers=2", "model.extra.feedforward_dim=64",
        "model.extra.num_queries=8",
    ])
    model = build_detector(config.model)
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
