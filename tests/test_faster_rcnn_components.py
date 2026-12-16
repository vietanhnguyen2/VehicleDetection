"""Unit tests for the local Faster R-CNN backbone options, anchors, sampling, losses and decoding."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch import nn

from src.detectors.local.faster_rcnn import ASPECT_RATIOS, ROI_BOX_WEIGHTS
from src.inference.faster_rcnn.postprocess import FasterRCNNPostProcessor, scale_boxes_to_original
from src.inference.faster_rcnn.proposals import ProposalGenerator
from src.models.backbones.resnet50 import ResNet50
from src.models.faster_rcnn import STRIDES, FasterRCNN
from src.ops.anchors import AnchorGenerator, BoxCoder
from src.ops.boxes import clip_boxes_to_image, usable_boxes
from src.training.faster_rcnn.box_sampling import RoISampler, match_boxes, sample_boxes
from src.training.faster_rcnn.loss import RoIBoxLoss, RPNLoss


def test_resnet_returns_c2_and_supports_group_norm_only_without_imagenet() -> None:
    backbone = ResNet50(norm_layer=partial(nn.GroupNorm, 32), return_c2=True)
    features = backbone(torch.rand(1, 3, 64, 96))
    assert features["c2"].shape == (1, 256, 16, 24)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in backbone.modules())
    assert "c2" not in ResNet50()(torch.rand(1, 3, 64, 96))
    with pytest.raises(ValueError, match="BatchNorm"):
        ResNet50(pretrained=True, norm_layer=partial(nn.GroupNorm, 32))


def test_network_returns_p2_to_p6_and_head_shapes() -> None:
    network = FasterRCNN(num_classes=4)
    features = network.features(torch.rand(1, 3, 64, 96))
    assert [tuple(f.shape[-2:]) for f in features] == [(16, 24), (8, 12), (4, 6), (2, 3), (1, 2)]
    logits, deltas = network.rpn(features)
    assert logits[0].shape == (1, 16 * 24 * 3) and deltas[0].shape == (1, 16 * 24 * 3, 4)
    class_logits, box_deltas = network.roi_head(features[:4], [torch.tensor([[0., 0., 40., 40.]])])
    assert class_logits.shape == (1, 5) and box_deltas.shape == (1, 5, 4)


def test_anchors_are_location_major_with_rounded_half_sizes() -> None:
    generator = AnchorGenerator(sizes=((32,),) * 5, aspect_ratios=ASPECT_RATIOS, strides=STRIDES)
    anchors = generator([(2, 3)] * 5)[0]
    assert anchors.shape == (2 * 3 * 3, 4)
    # Height/width ratio 0.5, 1, 2 at the first cell; the second cell shifts by stride 4.
    torch.testing.assert_close(anchors[:3], torch.tensor(
        [[-23.0, -11.0, 23.0, 11.0], [-16.0, -16.0, 16.0, 16.0], [-11.0, -23.0, 11.0, 23.0]]
    ))
    torch.testing.assert_close(anchors[3] - anchors[0], torch.tensor([4.0, 0.0, 4.0, 0.0]))


def test_box_helpers_clip_and_filter() -> None:
    boxes = torch.tensor([[-5.0, 2.0, 50.0, 40.0], [10.0, 10.0, 10.0, 20.0], [0.0, 0.0, float("inf"), 5.0]])
    torch.testing.assert_close(clip_boxes_to_image(boxes[:1], (30, 40)), torch.tensor([[0.0, 2.0, 40.0, 30.0]]))
    assert usable_boxes(boxes).tolist() == [True, False, False]
    assert usable_boxes(torch.tensor([[0.0, 0.0, 0.5, 4.0]]), min_size=1.0).tolist() == [False]


def test_matching_keeps_best_anchor_and_sampling_respects_budget() -> None:
    anchors = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 30.0, 30.0], [50.0, 50.0, 60.0, 60.0]])
    target = torch.tensor([[0.0, 0.0, 20.0, 20.0]])
    _, labels = match_boxes(anchors, target, foreground_iou=0.7, background_iou=0.3)
    assert labels.tolist() == [0, -1, 0]
    matched, labels = match_boxes(anchors, target, foreground_iou=0.7, background_iou=0.3, keep_best=True)
    assert labels.tolist() == [0, 1, 0] and matched.tolist() == [0, 0, 0]

    labels = torch.tensor([1] * 10 + [0] * 100 + [-1] * 5)
    positive, negative = sample_boxes(labels, total=32, positive_fraction=0.25)
    assert len(positive) == 8 and len(negative) == 24
    assert (labels[positive] == 1).all() and (labels[negative] == 0).all()


def test_roi_sampler_adds_ground_truth_and_shifts_labels_for_background() -> None:
    sampler = RoISampler(BoxCoder(ROI_BOX_WEIGHTS))
    target = {"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]), "labels": torch.tensor([2])}
    samples, labels, box_targets = sampler([torch.tensor([[60.0, 60.0, 90.0, 90.0]])], [target])
    assert len(samples[0]) == 2
    assert sorted(labels.tolist()) == [0, 3]
    torch.testing.assert_close(box_targets, torch.zeros(1, 4))


def test_losses_are_finite_and_regression_is_zero_for_exact_boxes() -> None:
    coder = BoxCoder()
    anchors = torch.tensor([[0.0, 0.0, 20.0, 20.0], [40.0, 40.0, 60.0, 60.0]])
    level = (torch.tensor([5.0, -5.0]), torch.zeros(2, 4), anchors, torch.tensor([True, True]))
    losses = RPNLoss(coder)([[level]], [anchors[:1]])
    assert losses["loss_rpn_box_reg"].item() == 0
    assert 0 < losses["loss_objectness"].item() < 0.01

    roi = RoIBoxLoss()(torch.tensor([[0.0, 9.0], [9.0, 0.0]]), torch.zeros(2, 2, 4),
                       torch.tensor([1, 0]), torch.zeros(1, 4))
    assert roi["loss_box_reg"].item() == 0 and roi["loss_classifier"].item() < 0.01


def test_proposals_stay_inside_the_image_and_respect_the_limit() -> None:
    generator = ProposalGenerator(BoxCoder(), train_topk=5, test_topk=3)
    anchors = torch.tensor([[x, 0.0, x + 20.0, 20.0] for x in range(0, 100, 10)], dtype=torch.float32)
    level = (torch.linspace(-1, 1, 10), torch.zeros(10, 4), anchors, torch.ones(10, dtype=torch.bool))
    proposals = generator([level], (30, 60), training=False)
    assert len(proposals) <= 3
    assert (proposals >= 0).all() and (proposals[:, 2] <= 60).all() and (proposals[:, 3] <= 30).all()


def test_postprocessor_decodes_per_class_and_scales_to_original_size() -> None:
    processor = FasterRCNNPostProcessor(BoxCoder(ROI_BOX_WEIGHTS), score_threshold=0.5)
    class_logits = torch.tensor([[-5.0, -5.0, 5.0]])
    (result,) = processor(class_logits, torch.zeros(1, 3, 4), [torch.tensor([[10.0, 10.0, 30.0, 20.0]])],
                          [(50, 100)], [(100, 200)])
    assert result["labels"].tolist() == [1]
    torch.testing.assert_close(result["boxes"], torch.tensor([[20.0, 20.0, 60.0, 40.0]]))
    torch.testing.assert_close(
        scale_boxes_to_original(torch.tensor([[1.0, 2.0, 3.0, 4.0]]), (10, 20), (20, 20)),
        torch.tensor([[1.0, 4.0, 3.0, 8.0]]),
    )
