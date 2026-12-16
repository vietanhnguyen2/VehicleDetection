"""Tests for D6 ignore-region filtering, DetectionEvaluator subgroups, and speed benchmarker."""

from __future__ import annotations

import pytest
import torch

from src.data import DetectionPrediction
from src.detectors import build_detector
from src.evaluation import (
    DetectionEvaluator,
    benchmark_detector,
    box_ignore_fraction,
    evaluate_detector,
    filter_ignored_detections,
    format_benchmark_markdown,
    format_evaluation_report,
    mark_ignored_ground_truth,
)


def test_ignore_fraction_union_does_not_double_count() -> None:
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])  # area = 100
    # Two identical overlapping ignore regions each covering the left half (area 50).
    # Union area is 50 (fraction 0.5), NOT 100.
    regions = torch.tensor([[0.0, 0.0, 5.0, 10.0], [0.0, 0.0, 5.0, 10.0]])
    frac = box_ignore_fraction(box, regions)
    assert float(frac[0]) == pytest.approx(0.5, abs=1e-5)

    pred = DetectionPrediction(
        boxes=torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
        scores=torch.tensor([0.9, 0.8]),
        labels=torch.tensor([0, 1], dtype=torch.int64),
    )
    filtered = filter_ignored_detections(pred, regions, threshold=0.5)
    assert len(filtered.boxes) == 1
    assert int(filtered.labels[0]) == 1

    gt_mask = mark_ignored_ground_truth(pred.boxes, regions, threshold=0.5)
    assert gt_mask.tolist() == [True, False]


def test_evaluator_perfect_zero_ignore_and_subgroups() -> None:
    class_names = ("car", "bus", "van", "others")
    target = {
        # box 0: small (20x20=400 < 32^2), none occlusion
        # box 1: large (100x100=10000 >= 96^2), heavy vehicle occlusion
        # box 2: inside ignored region -> marked ignored under D6
        "boxes": torch.tensor(
            [
                [10.0, 10.0, 30.0, 30.0],
                [50.0, 50.0, 150.0, 150.0],
                [200.0, 0.0, 220.0, 20.0],
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor([0, 1, 0], dtype=torch.int64),
        "image_id": 1,
        "original_size": (240, 240),
        "ignored_regions": torch.tensor([[195.0, 0.0, 240.0, 30.0]], dtype=torch.float32),
        "occlusion_ratio": torch.tensor([0.0, 0.7, 0.0], dtype=torch.float32),
        "occlusion_source": ["none", "vehicle", "none"],
    }
    perfect_pred = DetectionPrediction(
        boxes=torch.tensor(
            [[10.0, 10.0, 30.0, 30.0], [50.0, 50.0, 150.0, 150.0]], dtype=torch.float32
        ),
        scores=torch.tensor([0.95, 0.90], dtype=torch.float32),
        labels=torch.tensor([0, 1], dtype=torch.int64),
    )

    ev = DetectionEvaluator(
        class_names, backend="simple", apply_ignore_regions=True, compute_subgroups=True
    )
    ev.update([perfect_pred], [target])
    res = ev.compute()
    assert res["map"] == pytest.approx(1.0)
    assert res["map_50"] == pytest.approx(1.0)
    assert res["map_small"] == pytest.approx(1.0)
    assert res["map_large"] == pytest.approx(1.0)
    assert res["subgroups"]["occlusion_level"]["heavy"]["map"] == pytest.approx(1.0)
    assert res["subgroups"]["occlusion_source"]["vehicle"]["num_gt"] == 1
    assert res["per_class"]["car"]["num_gt"] == 1  # box 2 was ignored by D6
    assert "mAP @[0.50:0.95]" in format_evaluation_report(res, global_step=10)

    # Empty prediction should yield 0.0 mAP.
    empty_pred = DetectionPrediction(
        boxes=torch.zeros((0, 4), dtype=torch.float32),
        scores=torch.zeros((0,), dtype=torch.float32),
        labels=torch.zeros((0,), dtype=torch.int64),
    )
    ev.reset()
    ev.update([empty_pred], [target])
    res_zero = ev.compute()
    assert res_zero["map"] == pytest.approx(0.0)


def test_evaluate_detector_preserves_modes_and_benchmark_runs(smoke_config) -> None:
    from src.data import build_dataloaders

    loaders = build_dataloaders(smoke_config)
    model = build_detector(smoke_config.model)
    model.train()
    model.backbone.eval()  # Intentionally mixed submodule mode

    ev = DetectionEvaluator(smoke_config.model.class_names, backend="simple")
    results = evaluate_detector(model, loaders.val, ev, device="cpu", verbose=False)
    assert "map" in results
    assert model.training is True
    assert model.backbone.training is False

    report = benchmark_detector(model, smoke_config, device="cpu")
    assert report["timing"]["fps"] > 0.0
    assert report["profile"]["total_params"] > 0
    md = format_benchmark_markdown([report])
    assert smoke_config.experiment_id in md


@pytest.mark.parametrize("max_detections", [1, 5, 10, 50, 100, 200])
def test_coco_metrics_respect_custom_detection_limit(max_detections):
    pytest.importorskip("pycocotools")
    target = {
        "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0], [30.0, 0.0, 50.0, 20.0]]),
        "labels": torch.tensor([0, 0]),
        "image_id": 1,
        "original_size": (128, 128),
    }
    prediction = DetectionPrediction(
        boxes=target["boxes"].clone(),
        scores=torch.tensor([0.9, 0.8]),
        labels=target["labels"].clone(),
    )
    evaluator = DetectionEvaluator(("car",), backend="coco", max_detections=max_detections)
    evaluator.update([prediction], [target])
    result = evaluator.compute()
    expected = 51 / 101 if max_detections == 1 else 1.0
    assert result["map"] == pytest.approx(expected)
    assert result["per_class"]["car"]["ap"] == pytest.approx(expected)
    assert result["mar_100"] == pytest.approx(0.5 if max_detections == 1 else 1.0)


@pytest.mark.parametrize("backend", ["simple", "coco"])
def test_size_metrics_ignore_unmatched_predictions_outside_bucket(backend):
    if backend == "coco":
        pytest.importorskip("pycocotools")
    target = {
        "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
        "labels": torch.tensor([0]),
        "image_id": 1,
        "original_size": (512, 512),
    }
    prediction = DetectionPrediction(
        boxes=torch.tensor([[100.0, 100.0, 300.0, 300.0], [0.0, 0.0, 20.0, 20.0]]),
        scores=torch.tensor([0.99, 0.9]),
        labels=torch.tensor([0, 0]),
    )
    evaluator = DetectionEvaluator(("car",), backend=backend)
    evaluator.update([prediction], [target])
    result = evaluator.compute()
    assert result["map"] == pytest.approx(0.5)
    assert result["map_small"] == pytest.approx(1.0)
    assert result["subgroups"]["size_coco"]["small"]["map"] == pytest.approx(1.0)
    assert result["subgroups"]["size_detrac"]["small"]["map"] == pytest.approx(1.0)
