"""Hand-checked tests for FCOS decoding and class-wise NMS."""

import math

import torch

from src.inference.fcos.postprocess import FCOSPostProcessor, decode_ltrb
from src.ops.boxes import batched_nms, nms


def make_predictions(width=2):
    """Create quiet prediction levels with controllable P3 candidates."""
    branches = ({}, {}, {})
    for name in ("p3", "p4", "p5", "p6", "p7"):
        size = width if name == "p3" else 1
        branches[0][name] = torch.full((1, 2, 1, size), -100.0)
        branches[1][name] = torch.ones(1, 4, 1, size)
        branches[2][name] = torch.zeros(1, 1, 1, size)
    return branches


def test_decode_uses_pixel_distances_without_a_second_stride_factor():
    decoded = decode_ltrb(torch.tensor([[12.0, 20.0]]), torch.tensor([[2.0, 3.0, 4.0, 5.0]]))
    torch.testing.assert_close(decoded, torch.tensor([[10.0, 17.0, 16.0, 25.0]]))


def test_nms_suppresses_only_overlapping_boxes_of_the_same_class():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    labels = torch.tensor([0, 0, 1])
    assert batched_nms(boxes, scores, labels, 0.5).tolist() == [0, 2]
    assert nms(boxes, torch.ones(3), 0.5).tolist() == [0]
    assert nms(boxes, scores, 1.0).tolist() == [0, 1, 2]


def test_nms_and_batched_nms_max_detections_match_full_slice_including_ties():
    generator = torch.Generator().manual_seed(17)
    starts = torch.rand((60, 2), generator=generator) * 200.0
    boxes = torch.cat((starts, starts + 10.0 + torch.rand((60, 2), generator=generator) * 30.0), -1)
    # Include both distinct scores and exact ties across classes.
    scores = torch.cat((torch.full((25,), 0.5), torch.rand((35,), generator=generator)))
    labels = torch.randint(0, 4, (60,), generator=generator)
    for limit in (1, 5, 15, 60):
        assert nms(boxes, scores, 0.5, max_detections=limit).tolist() == nms(boxes, scores, 0.5)[
            :limit
        ].tolist()
        assert (
            batched_nms(boxes, scores, labels, 0.5, max_detections=limit).tolist()
            == batched_nms(boxes, scores, labels, 0.5)[:limit].tolist()
        )


def test_postprocess_rejects_padding_clips_and_restores_original_coordinates():
    predictions = make_predictions()
    logit = math.log(0.81 / 0.19)
    predictions[0]["p3"][0, 0, 0] = torch.tensor([logit, 20.0])
    predictions[2]["p3"][0, 0, 0] = logit
    predictions[1]["p3"].fill_(8.0)
    output = FCOSPostProcessor()(predictions, [(8, 8)], [(16, 24)])[0]
    torch.testing.assert_close(output["boxes"], torch.tensor([[0.0, 0.0, 24.0, 16.0]]))
    torch.testing.assert_close(output["scores"], torch.tensor([0.81]))
    assert output["labels"].tolist() == [0]


def test_postprocess_applies_topk_and_final_detection_limit():
    predictions = make_predictions(width=4)
    predictions[0]["p3"][0, 0, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    output = FCOSPostProcessor(pre_nms_topk=3, max_detections=2)(predictions, [(8, 32)])[0]
    assert len(output["boxes"]) == 2
    assert (output["scores"][:-1] >= output["scores"][1:]).all()
    torch.testing.assert_close(output["boxes"][:, 0], torch.tensor([27.0, 19.0]))


def test_postprocess_discards_invalid_and_zero_area_boxes():
    predictions = make_predictions()
    predictions[0]["p3"].fill_(20.0)
    predictions[1]["p3"][0, :, 0, 0] = float("inf")
    predictions[1]["p3"][0, :, 0, 1] = 0.0
    output = FCOSPostProcessor()(predictions, [(8, 16)])[0]
    assert output["boxes"].shape == (0, 4)
    assert output["scores"].shape == (0,)
    assert output["labels"].dtype == torch.int64


def test_reference_batched_nms_matches_torchvision_batched_nms():
    from torchvision.ops import batched_nms as tv_batched_nms

    generator = torch.Generator().manual_seed(42)
    starts = torch.rand((80, 2), generator=generator) * 200.0
    boxes = torch.cat((starts, starts + 10.0 + torch.rand((80, 2), generator=generator) * 40.0), -1)
    scores = torch.rand((80,), generator=generator)
    labels = torch.randint(0, 4, (80,), generator=generator)

    ref_keep = batched_nms(boxes, scores, labels, 0.5, max_detections=25)
    tv_keep = tv_batched_nms(boxes, scores, labels, 0.5)[:25]
    assert ref_keep.tolist() == tv_keep.tolist()
