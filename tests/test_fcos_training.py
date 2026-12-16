"""Tests for canonical FCOS targets and detection losses."""

import math

import pytest
import torch

from src.training.fcos.loss import (
    FCOSLoss,
    classification_loss,
    giou_loss_ltrb,
)
from src.training.fcos.target_assignment import TargetAssigner


def make_features(batch_size=1, p3_size=(2, 2)):
    """Create small feature maps for hand-checked target assignments."""
    return {
        name: torch.zeros(batch_size, 32, *(p3_size if name == "p3" else (1, 1)))
        for name in ("p3", "p4", "p5", "p6", "p7")
    }


def test_assignment_uses_xyxy_smallest_box_and_excludes_padding():
    targets = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 16.0, 16.0]]),
            "labels": torch.tensor([0, 3]),
        }
    ]
    assigned = TargetAssigner(num_classes=4)(make_features(), targets, [(12, 12)])

    assert assigned["labels"].tolist() == [[1, -1, -1, -1, 0, -1, -1, -1]]
    torch.testing.assert_close(assigned["regression"][0, 0], torch.tensor([4.0, 4.0, 4.0, 4.0]))
    assert assigned["centerness"][0, 0].item() == 1.0
    assert assigned["positive_mask"].sum().item() == 1
    assert assigned["num_points_per_level"] == (4, 1, 1, 1, 1)
    torch.testing.assert_close(
        assigned["points"][:4], torch.tensor([[4.0, 4.0], [12.0, 4.0], [4.0, 12.0], [12.0, 12.0]])
    )


def test_assignment_maps_last_class_and_keeps_input_unchanged():
    boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0]])
    labels = torch.tensor([3])
    assigned = TargetAssigner(num_classes=4)(
        make_features(),
        [{"boxes": boxes, "labels": labels}],
        [(16, 16)],
    )
    assert assigned["labels"][0, :4].tolist() == [4, 4, 4, 4]
    torch.testing.assert_close(boxes, torch.tensor([[0.0, 0.0, 16.0, 16.0]]))
    assert labels.tolist() == [3]


def test_assignment_center_sampling_restricts_positives():
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 40.0, 40.0]]), "labels": torch.tensor([0])}]
    features = make_features(p3_size=(5, 5))
    all_points = TargetAssigner(num_classes=4)(features, targets, [(40, 40)])
    centered = TargetAssigner(num_classes=4, center_sampling_radius=0.5)(
        features, targets, [(40, 40)]
    )
    assert all_points["positive_mask"].sum().item() == 25
    assert centered["positive_mask"].sum().item() == 1
    assert centered["centerness"][0, 12].item() == 1.0


def test_assignment_respects_regression_ranges():
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 128.0, 128.0]]), "labels": torch.tensor([0])}]
    assigned = TargetAssigner(num_classes=4)(make_features(p3_size=(1, 1)), targets, [(128, 128)])
    assert assigned["labels"].tolist() == [[0, 1, 0, 0, 0]]


@pytest.mark.parametrize(
    "boxes,labels",
    [
        ([[0.0, 0.0, float("nan"), 8.0]], [0]),
        ([[0.0, 0.0, 8.0, 8.0]], [4]),
        ([[0.0, 0.0, 8.0, 8.0]], [-1]),
        ([[8.0, 0.0, 8.0, 8.0]], [0]),
    ],
)
def test_assignment_rejects_invalid_targets(boxes, labels):
    with pytest.raises(ValueError):
        TargetAssigner(num_classes=4)(
            make_features(),
            [{"boxes": torch.tensor(boxes), "labels": torch.tensor(labels)}],
            [(16, 16)],
        )


def test_focal_and_giou_match_hand_calculations():
    logits = torch.zeros(1, 2, 1, requires_grad=True)
    focal = classification_loss(logits, torch.tensor([[1, 0]]))
    torch.testing.assert_close(focal, torch.tensor(0.25 * math.log(2)))
    distances = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    torch.testing.assert_close(giou_loss_ltrb(distances, distances), torch.tensor([0.0]))
    torch.testing.assert_close(giou_loss_ltrb(distances, distances * 2), torch.tensor([0.75]))


def test_padding_logits_do_not_affect_classification_loss():
    labels = torch.tensor([[1, -1]])
    first = classification_loss(torch.tensor([[[0.0], [0.0]]]), labels)
    second = classification_loss(torch.tensor([[[0.0], [100.0]]]), labels)
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("empty", [False, True])
def test_losses_are_finite_and_differentiable_with_or_without_gt(empty):
    features = make_features()
    target = {
        "boxes": torch.zeros(0, 4) if empty else torch.tensor([[0.0, 0.0, 16.0, 16.0]]),
        "labels": torch.zeros(0, dtype=torch.int64) if empty else torch.tensor([3]),
    }
    assigned = TargetAssigner(num_classes=4)(features, [target], [(16, 16)])
    predictions = tuple(
        {
            name: torch.full((1, channels, *feature.shape[-2:]), value, requires_grad=True)
            for name, feature in features.items()
        }
        for channels, value in ((4, 0.0), (4, 1.0), (1, 0.0))
    )
    losses = FCOSLoss()(predictions, assigned)
    assert set(losses) == {"classification", "regression", "centerness"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert losses["classification"] > 0
    if empty:
        assert losses["regression"].item() == losses["centerness"].item() == 0
    sum(losses.values()).backward()
    for branch in predictions:
        for value in branch.values():
            assert value.grad is not None
            assert torch.isfinite(value.grad).all()
