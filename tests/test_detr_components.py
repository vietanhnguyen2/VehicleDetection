"""Unit tests for DETR box ops, Hungarian matching, set loss, decoding and input masks."""

from __future__ import annotations

import pytest
import torch
from torchvision.ops import generalized_box_iou as tv_generalized_box_iou
from torchvision.ops import generalized_box_iou_loss

from src.data.collate import batch_images_with_mask
from src.inference.detr.postprocess import DETRPostProcessor
from src.ops.boxes import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
    normalized_cxcywh_to_xyxy,
    xyxy_to_normalized_cxcywh,
)
from src.ops.losses import giou_loss_xyxy
from src.training.detr.loss import DETRLoss
from src.training.detr.matcher import HungarianMatcher


def _random_xyxy(count: int, generator: torch.Generator) -> torch.Tensor:
    top_left = torch.rand(count, 2, generator=generator) * 0.6
    size = torch.rand(count, 2, generator=generator) * 0.4 + 0.01
    return torch.cat((top_left, top_left + size), dim=-1)


def test_box_format_conversions_roundtrip_and_clip_to_image() -> None:
    boxes = torch.tensor([[4.0, 8.0, 36.0, 24.0], [0.0, 0.0, 160.0, 128.0]])
    torch.testing.assert_close(box_cxcywh_to_xyxy(box_xyxy_to_cxcywh(boxes)), boxes)
    normalized = xyxy_to_normalized_cxcywh(boxes, height=128, width=160)
    torch.testing.assert_close(normalized[1], torch.tensor([0.5, 0.5, 1.0, 1.0]))
    torch.testing.assert_close(normalized_cxcywh_to_xyxy(normalized, 128, 160), boxes)

    outside = normalized_cxcywh_to_xyxy(torch.tensor([[0.95, 0.05, 0.3, 0.3]]), 100, 200)
    torch.testing.assert_close(outside, torch.tensor([[160.0, 0.0, 200.0, 20.0]]))
    assert xyxy_to_normalized_cxcywh(torch.empty(0, 4), 10, 10).shape == (0, 4)
    assert normalized_cxcywh_to_xyxy(torch.empty(0, 4), 10, 10).shape == (0, 4)


def test_generalized_box_iou_and_loss_match_torchvision() -> None:
    generator = torch.Generator().manual_seed(0)
    boxes1, boxes2 = _random_xyxy(7, generator), _random_xyxy(5, generator)
    torch.testing.assert_close(
        generalized_box_iou(boxes1, boxes2), tv_generalized_box_iou(boxes1, boxes2),
    )
    torch.testing.assert_close(
        giou_loss_xyxy(boxes1[:5], boxes2),
        generalized_box_iou_loss(boxes1[:5], boxes2, reduction="none"),
        rtol=1e-5, atol=1e-6,
    )


def test_hungarian_matcher_assigns_each_target_once() -> None:
    boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2], [0.5, 0.5, 0.3, 0.3]])
    logits = torch.tensor([[5.0, 0.0, -5.0], [0.0, 5.0, -5.0], [0.0, 0.0, 5.0]])
    target = {"boxes": boxes[:2].flip(0), "labels": torch.tensor([1, 0])}
    query_indices, target_indices = HungarianMatcher()(logits, boxes, target)
    assert query_indices.tolist() == [0, 1]
    assert target_indices.tolist() == [1, 0]

    empty = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
    assert all(len(indices) == 0 for indices in HungarianMatcher()(logits, boxes, empty))
    with pytest.raises(ValueError):
        HungarianMatcher(l1_weight=-1.0)


def test_detr_loss_is_zero_for_exact_boxes_and_handles_empty_images() -> None:
    boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2]], requires_grad=True)
    logits = torch.tensor([[5.0, 0.0, -5.0], [0.0, 5.0, -5.0]], requires_grad=True)
    target = {"boxes": boxes.detach().flip(0), "labels": torch.tensor([1, 0])}
    empty_target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}

    prediction = {"logits": logits.expand(2, -1, -1), "boxes": boxes.expand(2, -1, -1)}
    criterion = DETRLoss(num_classes=2)
    loss = criterion(prediction, [prediction], [target, empty_target])
    assert set(loss.losses) == {
        "classification", "box_l1", "box_giou",
        "classification_aux_0", "box_l1_aux_0", "box_giou_aux_0",
    }
    assert torch.isfinite(loss.total_loss)
    assert loss.losses["box_l1"].item() == 0
    assert loss.losses["box_giou"].item() < 1e-4
    loss.total_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    empty_prediction = {name: values[:1] for name, values in prediction.items()}
    empty_loss = criterion(empty_prediction, [], [empty_target])
    assert torch.isfinite(empty_loss.total_loss)
    assert empty_loss.losses["box_l1"].item() == empty_loss.losses["box_giou"].item() == 0


@pytest.mark.parametrize("use_softmax", [True, False])
def test_postprocessor_decodes_softmax_and_sigmoid_logits(use_softmax: bool) -> None:
    logits = torch.full((1, 2, 5 if use_softmax else 4), -5.0)
    logits[0, 0, 2] = 5.0
    boxes = torch.tensor([[[0.5, 0.5, 0.25, 0.25], [0.2, 0.2, 0.1, 0.1]]])
    (decoded,) = DETRPostProcessor(4, score_threshold=0.5, max_detections=10)(
        logits, boxes, [(100, 200)],
    )
    assert decoded["labels"].tolist() == [2]
    assert decoded["labels"].dtype == torch.int64
    torch.testing.assert_close(decoded["boxes"], torch.tensor([[75.0, 37.5, 125.0, 62.5]]))


def test_postprocessor_limits_detections_and_validates_inputs() -> None:
    logits, boxes = torch.randn(1, 20, 5), torch.rand(1, 20, 4) * 0.5 + 0.25
    (decoded,) = DETRPostProcessor(4, score_threshold=0.0, max_detections=3)(
        logits, boxes, [(50, 50)],
    )
    assert len(decoded["scores"]) == 3
    assert (decoded["scores"][:-1] >= decoded["scores"][1:]).all()
    with pytest.raises(ValueError):
        DETRPostProcessor(4)(torch.randn(1, 20, 7), boxes, [(50, 50)])
    with pytest.raises(ValueError):
        DETRPostProcessor(4, score_threshold=1.5)


def test_batch_images_with_mask_marks_real_pixels_only() -> None:
    values, mask, sizes = batch_images_with_mask([torch.ones(3, 2, 3), torch.ones(3, 4, 1)])
    assert values.shape == (2, 3, 32, 32)
    assert mask.dtype == torch.long and mask.shape == (2, 32, 32)
    assert sizes == [(2, 3), (4, 1)]
    assert mask[0].sum() == 6 and mask[1].sum() == 4
    assert mask[0, :2, :3].all() and mask[1, :4, :1].all()
