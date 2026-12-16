"""Unit tests for RetinaNet anchors, box coding, matching, losses and postprocessing."""

import math

import pytest
import torch

from src.inference.retinanet.postprocess import RetinaNetPostProcessor
from src.models.retinanet import RetinaNet
from src.models.retinanet.head import RetinaNetHead
from src.ops.anchors import (
    AnchorGenerator,
    BoxCoder,
    cell_anchors,
    grid_anchors,
    octave_anchor_sizes,
)
from src.training.retinanet.anchor_matching import (
    BACKGROUND,
    IGNORE,
    AnchorMatcher,
    match_anchors,
)
from src.training.retinanet.loss import RetinaNetLoss, flatten_predictions

LEVELS = ("p3", "p4", "p5", "p6", "p7")


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_octave_sizes_follow_paper_defaults():
    sizes = octave_anchor_sizes()
    assert sizes[0] == (32, 40, 50)
    assert sizes[-1] == (512, 645, 812)
    assert len(sizes) == 5
    with pytest.raises(ValueError):
        octave_anchor_sizes((32,), 0)


def test_cell_anchors_keep_area_and_aspect_ratio():
    anchors = cell_anchors((32,), (0.5, 1.0, 2.0))
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    # Centered at zero, ratio = height / width.
    torch.testing.assert_close(anchors[:, :2], -anchors[:, 2:])
    assert heights[0] < widths[0] and heights[2] > widths[2]
    torch.testing.assert_close(widths[1], torch.tensor(32.0))
    assert torch.allclose(widths * heights, torch.full((3,), 1024.0), rtol=0.05)


def test_grid_anchors_are_location_major_with_anchor_fastest():
    base = cell_anchors((8, 16), (1.0,))
    anchors = grid_anchors(2, 3, stride=8, base_anchors=base)
    assert anchors.shape == (2 * 3 * 2, 4)
    torch.testing.assert_close(anchors[0], base[0])
    torch.testing.assert_close(anchors[1], base[1])
    # Third anchor is the next column (x shift 8), first row.
    torch.testing.assert_close(anchors[2], base[0] + torch.tensor([8.0, 0.0, 8.0, 0.0]))
    # Second row starts after three columns.
    torch.testing.assert_close(anchors[6], base[0] + torch.tensor([0.0, 8.0, 0.0, 8.0]))


def test_anchor_generator_counts_and_validation():
    generator = AnchorGenerator()
    assert generator.num_anchors_per_location == 9
    shapes = [(8, 12), (4, 6), (2, 3), (1, 2), (1, 1)]
    anchors = generator(shapes)
    assert [len(level) for level in anchors] == [h * w * 9 for h, w in shapes]
    with pytest.raises(ValueError):
        AnchorGenerator(sizes=((32,), (64, 80)))
    with pytest.raises(ValueError):
        generator(shapes[:4])


def test_box_coder_round_trip_and_clamp():
    coder = BoxCoder(weights=(10.0, 10.0, 5.0, 5.0))
    anchors = torch.tensor([[0.0, 0.0, 32.0, 32.0], [10.0, 20.0, 50.0, 40.0]])
    boxes = torch.tensor([[2.0, 4.0, 30.0, 40.0], [5.0, 15.0, 70.0, 60.0]])
    deltas = coder.encode(boxes, anchors)
    torch.testing.assert_close(coder.decode(deltas, anchors), boxes)
    huge = torch.tensor([[0.0, 0.0, 100.0, 100.0]])
    decoded = coder.decode(huge, anchors[:1])
    assert torch.isfinite(decoded).all()
    torch.testing.assert_close(decoded[0, 2] - decoded[0, 0], torch.tensor(32.0 * 1000.0 / 16))


def test_match_anchors_thresholds_ignore_and_low_quality():
    # Columns: anchors; rows: GT boxes.
    iou = torch.tensor(
        [
            [0.70, 0.45, 0.10, 0.30, 0.0],
            [0.20, 0.42, 0.35, 0.38, 0.0],
        ]
    )
    strict = match_anchors(iou.clone(), allow_low_quality_matches=False)
    assert strict.tolist() == [0, IGNORE, BACKGROUND, BACKGROUND, BACKGROUND]

    # GT 1 has no anchor >= 0.5; its best anchor (0.42, column 1) becomes positive
    # and keeps that anchor's own best GT, which is GT 0 (0.45).
    relaxed = match_anchors(iou.clone())
    assert relaxed.tolist() == [0, 0, BACKGROUND, BACKGROUND, BACKGROUND]

    empty = match_anchors(torch.zeros(0, 5))
    assert empty.tolist() == [BACKGROUND] * 5

    # A GT that overlaps nothing must not turn zero-IoU anchors positive.
    no_overlap = match_anchors(torch.zeros(1, 3))
    assert no_overlap.tolist() == [BACKGROUND] * 3


def test_anchor_matcher_labels_and_targets():
    coder = BoxCoder()
    anchors = torch.tensor(
        [
            [0.0, 0.0, 32.0, 32.0],
            [2.0, 2.0, 34.0, 34.0],
            [100.0, 100.0, 132.0, 132.0],
            [12.0, 0.0, 44.0, 32.0],
        ]
    )
    matcher = AnchorMatcher(num_classes=4, box_coder=coder, allow_low_quality_matches=False)
    targets = [
        {"boxes": torch.tensor([[0.0, 0.0, 32.0, 32.0]]), "labels": torch.tensor([2])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    assigned = matcher(anchors, targets)
    # IoU: 1.0, ~0.78, 0, 0.45 (ignored).
    assert assigned["labels"][0].tolist() == [3, 3, 0, -1]
    assert assigned["labels"][1].tolist() == [0, 0, 0, 0]
    torch.testing.assert_close(assigned["regression"][0, 0], torch.zeros(4))
    torch.testing.assert_close(
        coder.decode(assigned["regression"][0, 1:2], anchors[1:2]), targets[0]["boxes"]
    )
    with pytest.raises(ValueError):
        matcher(anchors, [{"boxes": torch.zeros(1, 4), "labels": torch.tensor([0])}])
    with pytest.raises(ValueError):
        matcher(anchors, [{"boxes": torch.tensor([[0.0, 0, 8, 8]]), "labels": torch.tensor([4])}])


def _random_predictions(batch_size, num_classes, num_anchors, shapes, seed=0):
    generator = torch.Generator().manual_seed(seed)
    logits, deltas = {}, {}
    for name, (height, width) in zip(LEVELS, shapes):
        logits[name] = torch.randn(
            batch_size, num_anchors * num_classes, height, width, generator=generator
        )
        deltas[name] = 0.1 * torch.randn(
            batch_size, num_anchors * 4, height, width, generator=generator
        )
    return logits, deltas


def test_flatten_predictions_matches_anchor_order():
    logits, deltas = _random_predictions(1, 3, 2, [(2, 3), (1, 2), (1, 1), (1, 1), (1, 1)])
    flat_logits, flat_deltas = flatten_predictions((logits, deltas), num_classes=3)
    assert flat_logits.shape == (1, (6 + 2 + 1 + 1 + 1) * 2, 3)
    # Entry 1 = row 0, col 0, anchor 1; entry 2 = row 0, col 1, anchor 0.
    torch.testing.assert_close(flat_logits[0, 1], logits["p3"][0, 3:6, 0, 0])
    torch.testing.assert_close(flat_logits[0, 2], logits["p3"][0, 0:3, 0, 1])
    torch.testing.assert_close(flat_deltas[0, 1], deltas["p3"][0, 4:8, 0, 0])


@pytest.mark.parametrize("box_loss", ["smooth_l1", "l1", "giou"])
def test_loss_is_finite_with_and_without_positives(box_loss):
    shapes = [(4, 6), (2, 3), (1, 2), (1, 1), (1, 1)]
    coder = BoxCoder()
    generator = AnchorGenerator()
    anchors = torch.cat(generator(shapes))
    predictions = _random_predictions(2, 4, 9, shapes)
    for tensors in predictions:
        for value in tensors.values():
            value.requires_grad_(True)
    matcher = AnchorMatcher(num_classes=4, box_coder=coder)
    targets = [
        {"boxes": torch.tensor([[4.0, 4.0, 40.0, 30.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    criterion = RetinaNetLoss(num_classes=4, box_coder=coder, box_loss=box_loss)
    losses = criterion(predictions, matcher(anchors, targets), anchors)
    assert set(losses) == {"classification", "regression"}
    assert all(torch.isfinite(value) for value in losses.values())
    sum(losses.values()).backward()
    assert predictions[1]["p3"].grad.abs().sum() > 0

    empty = [targets[1], targets[1]]
    losses = criterion(predictions, matcher(anchors, empty), anchors)
    assert losses["regression"].item() == 0.0
    assert torch.isfinite(losses["classification"])


def test_loss_rejects_bad_options():
    with pytest.raises(ValueError):
        RetinaNetLoss(num_classes=2, box_coder=BoxCoder(), box_loss="iou")
    with pytest.raises(ValueError):
        RetinaNetLoss(num_classes=2, box_coder=BoxCoder(), alpha=2.0)


def test_head_shapes_prior_bias_and_float_deltas():
    head = RetinaNetHead(num_classes=4, num_anchors=9, in_channels=32)
    features = {name: torch.randn(2, 32, size, size) for name, size in zip(LEVELS, (8, 4, 2, 1, 1))}
    logits, deltas = head(features)
    assert logits["p3"].shape == (2, 36, 8, 8)
    assert deltas["p7"].shape == (2, 36, 1, 1)
    assert deltas["p3"].dtype == torch.float32
    torch.testing.assert_close(
        head.cls_logits.bias, torch.full((36,), -math.log(99.0))
    )
    with pytest.raises(ValueError):
        RetinaNetHead(num_classes=0, num_anchors=9)


def test_retinanet_forward_returns_predictions_and_pyramid():
    model = RetinaNet(num_classes=3, pretrained_backbone=False).eval()
    with torch.no_grad():
        (logits, deltas), features = model(torch.randn(1, 3, 64, 96))
    assert logits["p3"].shape == (1, 27, 8, 12)
    assert deltas["p3"].shape == (1, 36, 8, 12)
    assert features["p7"].shape[-2:] == (1, 1)


def test_postprocess_decodes_filters_padding_and_rescales():
    coder = BoxCoder()
    shapes = [(3, 3), (1, 1), (1, 1), (1, 1), (1, 1)]
    generator = AnchorGenerator(sizes=((16,),) * 5, aspect_ratios=(1.0,))
    anchors = generator(shapes)
    logits = {name: torch.full((1, 2, h, w), -20.0) for name, (h, w) in zip(LEVELS, shapes)}
    deltas = {name: torch.zeros(1, 4, h, w) for name, (h, w) in zip(LEVELS, shapes)}
    # P3 cell (0, 0): anchor [-8, -8, 8, 8], class 1 confident.
    logits["p3"][0, 1, 0, 0] = 5.0
    # P3 cell (2, 2): anchor [8, 8, 24, 24] lies entirely in the padding of an 8x8 image.
    logits["p3"][0, 0, 2, 2] = 5.0
    processor = RetinaNetPostProcessor(coder, score_threshold=0.5, max_detections=10)
    result = processor((logits, deltas), anchors, image_sizes=[(8, 8)], original_sizes=[(16, 32)])[0]
    assert result["labels"].tolist() == [1]
    torch.testing.assert_close(result["boxes"], torch.tensor([[0.0, 0.0, 32.0, 16.0]]))
    torch.testing.assert_close(result["scores"], torch.sigmoid(torch.tensor([5.0])))

    with pytest.raises(ValueError):
        RetinaNetPostProcessor(coder, pre_nms_topk=0)
