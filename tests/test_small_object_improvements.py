"""Unit and integration tests for small-object detection improvements."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import ExperimentConfig, load_experiment_config
from src.data.transform import RandomScaleCrop
from src.detectors import build_detector
from src.ops.losses import nwd_loss_xyxy
from src.training.yolo26m.loss import box_overlap_loss

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "configs" / "experiments"


def _make_target(boxes: list[list[float]], labels: list[int], image_id: int = 1) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "image_id": image_id,
        "original_size": (64, 96),
    }


def test_nwd_loss_xyxy_properties_and_gradients() -> None:
    gt = torch.tensor([[10.0, 10.0, 26.0, 26.0], [40.0, 40.0, 56.0, 56.0]])
    identical = nwd_loss_xyxy(gt, gt)
    assert torch.all(identical < 1e-4)

    # Disjoint tiny boxes still produce bounded, finite loss and non-zero gradients.
    pred = torch.tensor([[30.0, 30.0, 46.0, 46.0], [10.0, 10.0, 22.0, 22.0]], requires_grad=True)
    loss = nwd_loss_xyxy(pred, gt, constant=12.8)
    assert loss.shape == (2,)
    assert torch.all((loss > 0.0) & (loss < 1.0))
    loss.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0

    # Empty batch stays safe and shape-preserving.
    empty = torch.zeros((0, 4))
    assert nwd_loss_xyxy(empty, empty).shape == (0,)

    with pytest.raises(ValueError, match="constant"):
        nwd_loss_xyxy(gt, gt, constant=0.0)


@pytest.mark.parametrize("scale_range", [(0.75, 0.85), (1.15, 1.25)])
def test_random_scale_crop_preserves_shape_syncs_targets_and_handles_empty(
    scale_range: tuple[float, float],
) -> None:
    torch.manual_seed(7)
    aug = RandomScaleCrop(scale_range=scale_range, p=1.0, min_box_size=2.0)
    image = torch.rand(3, 64, 96)
    target = {
        "boxes": torch.tensor([[10.0, 10.0, 34.0, 30.0], [50.0, 25.0, 74.0, 48.0]]),
        "labels": torch.tensor([0, 1], dtype=torch.int64),
        "area": torch.tensor([480.0, 552.0]),
        "iscrowd": torch.tensor([0, 0], dtype=torch.int64),
        "ignored_regions": torch.tensor([[0.0, 0.0, 16.0, 12.0]]),
        "occlusions": [[], []],
        "occlusion_source": ["none", "vehicle"],
    }
    out_img, out_tgt = aug(image, target)
    assert out_img.shape == (3, 64, 96)
    n_kept = len(out_tgt["boxes"])
    assert len(out_tgt["labels"]) == n_kept
    assert len(out_tgt["area"]) == n_kept
    assert len(out_tgt["iscrowd"]) == n_kept
    assert len(out_tgt["occlusions"]) == n_kept
    assert len(out_tgt["occlusion_source"]) == n_kept
    if n_kept > 0:
        assert (out_tgt["boxes"][:, 0::2] >= 0).all() and (out_tgt["boxes"][:, 0::2] <= 96).all()
        assert (out_tgt["boxes"][:, 1::2] >= 0).all() and (out_tgt["boxes"][:, 1::2] <= 64).all()
        assert (out_tgt["boxes"][:, 2:] > out_tgt["boxes"][:, :2]).all()

    # Empty 0-box image passes through cleanly.
    empty_target = {
        "boxes": torch.zeros((0, 4)),
        "labels": torch.zeros((0,), dtype=torch.int64),
        "ignored_regions": torch.zeros((0, 4)),
    }
    empty_img, empty_out = aug(image, empty_target)
    assert empty_img.shape == (3, 64, 96)
    assert empty_out["boxes"].shape == (0, 4)

    # p=0 is a strict no-op.
    noop_img, noop_tgt = RandomScaleCrop(scale_range=scale_range, p=0.0)(image, target)
    assert torch.equal(noop_img, image)
    assert torch.equal(noop_tgt["boxes"], target["boxes"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("scale_jitter_prob", -0.1),
        ("scale_jitter_prob", 1.2),
        ("scale_jitter_range", [1.2, 0.8]),
        ("scale_jitter_range", [0.0, 1.2]),
    ],
)
def test_scale_jitter_config_validation(key: str, value) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"data": {key: value}})


def test_fcos_p2_fpn_assigns_small_boxes_to_p2_and_trains_and_predicts() -> None:
    cfg = load_experiment_config(
        EXPERIMENTS_DIR / "fcos_r50_fpn_p2.yaml",
        overrides=[
            "model.pretrained_backbone=false",
            "model.min_size=64",
            "model.max_size=96",
        ],
    )
    det = build_detector(cfg.model)
    assert det.use_p2 is True
    assert det.level_names == ("p2", "p3", "p4", "p5", "p6")
    assert det.strides == (4, 8, 16, 32, 64)

    image = torch.rand(3, 64, 96)
    tiny_target = _make_target([[20.0, 20.0, 36.0, 36.0]], [0], image_id=1)  # 16x16 tiny box -> P2
    empty_target = _make_target([], [], image_id=2)

    batch, image_sizes, _, norm_targets = det._prepare_images([image], [tiny_target])
    _, features = det.network(batch)
    assert tuple(features) == ("p2", "p3", "p4", "p5", "p6")
    assert features["p2"].shape[-2:] == (16, 24)  # stride 4 on 64x96
    assigned = det.assigner(features, norm_targets, image_sizes)
    p2_count = assigned["num_points_per_level"][0]
    assert assigned["positive_mask"][0, :p2_count].sum() > 0

    # Mixed batch with normal + 0-box image trains cleanly and predicts.
    det.train()
    out = det.compute_loss([image, image], [tiny_target, empty_target])
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()
    preds = det.predict([image])
    assert len(preds) == 1 and preds[0].boxes.ndim == 2


def test_retinanet_small_anchors_and_giou_preset_trains_and_predicts() -> None:
    cfg = load_experiment_config(
        EXPERIMENTS_DIR / "retinanet_r50_fpn_small_giou_soict.yaml",
        overrides=[
            "model.pretrained_backbone=false",
            "model.min_size=64",
            "model.max_size=96",
        ],
    )
    assert cfg.model.extra["anchor_base_sizes"] == [16, 32, 64, 128, 256]
    assert cfg.model.extra["box_loss"] == "giou"
    det = build_detector(cfg.model)
    image = torch.rand(3, 64, 96)
    target = _make_target([[12.0, 12.0, 28.0, 28.0]], [1], image_id=1)
    det.train()
    out = det.compute_loss([image], [target])
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()
    preds = det.predict([image])
    assert len(preds) == 1


def test_faster_rcnn_giou_nwd_roi_loss_and_empty_image() -> None:
    cfg = load_experiment_config(
        EXPERIMENTS_DIR / "faster_rcnn_r50_fpn_small_nwd_soict.yaml",
        overrides=[
            "model.pretrained_backbone=false",
            "model.min_size=64",
            "model.max_size=96",
        ],
    )
    assert cfg.model.extra["roi_box_loss"] == "giou_nwd"
    assert cfg.model.extra["anchor_preset"] == "small"
    assert cfg.data.scale_jitter_prob == pytest.approx(0.5)

    det = build_detector(cfg.model)
    assert det.roi_loss.box_loss == "giou_nwd"
    image = torch.rand(3, 64, 96)
    target = _make_target([[12.0, 12.0, 32.0, 30.0]], [1], image_id=1)
    empty_target = _make_target([], [], image_id=2)

    det.train()
    out = det.compute_loss([image, image], [target, empty_target])
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()

    det.zero_grad()
    out_empty = det.compute_loss([image], [empty_target])
    assert torch.isfinite(out_empty.total_loss)
    out_empty.total_loss.backward()

    preds = det.predict([image])
    assert len(preds) == 1


def test_yolo26m_hybrid_ciou_nwd_loss_and_empty_image() -> None:
    # Verify nwd_weight=0 matches pure CIoU and nwd_weight=0.5 blends cleanly.
    pred = torch.tensor([[[10.0, 10.0, 26.0, 26.0], [40.0, 40.0, 56.0, 56.0]]])
    gt = torch.tensor([[[14.0, 14.0, 30.0, 30.0], [40.0, 40.0, 56.0, 56.0]]])
    scores = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    fg = torch.tensor([[True, True]])
    pure_ciou = box_overlap_loss(pred, gt, scores, fg, nwd_weight=0.0)
    hybrid = box_overlap_loss(pred, gt, scores, fg, nwd_weight=0.5, nwd_constant=12.8)
    assert torch.isfinite(pure_ciou) and torch.isfinite(hybrid)
    assert not torch.isclose(pure_ciou, hybrid)

    cfg = load_experiment_config(
        EXPERIMENTS_DIR / "yolo26m_small_nwd_soict.yaml",
        overrides=["model.pretrained_backbone=false"],
    )
    assert cfg.model.extra["nwd_weight"] == pytest.approx(0.5)
    assert cfg.data.scale_jitter_prob == pytest.approx(0.5)

    det = build_detector(cfg.model)
    image = torch.rand(3, 64, 96)
    target = _make_target([[10.0, 10.0, 28.0, 28.0]], [1], image_id=1)
    empty_target = _make_target([], [], image_id=2)
    det.train()
    out = det.compute_loss([image, image], [target, empty_target])
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()
    preds = det.predict([image])
    assert len(preds) == 1


def test_visualize_small_object_helpers() -> None:
    from scripts.visualize_small_object_cases import (
        compute_focus_crop_box,
        match_small_ground_truth,
    )

    gt_boxes = torch.tensor([[10.0, 10.0, 26.0, 26.0], [100.0, 100.0, 220.0, 220.0]])
    gt_labels = torch.tensor([1, 0], dtype=torch.int64)
    pred_boxes = torch.tensor([[10.0, 10.0, 26.0, 26.0]])
    pred_labels = torch.tensor([1], dtype=torch.int64)
    is_small, is_det = match_small_ground_truth(gt_boxes, gt_labels, pred_boxes, pred_labels)
    assert is_small.tolist() == [True, False]
    assert is_det.tolist() == [True, False]

    crop = compute_focus_crop_box(gt_boxes[:1], (640, 360))
    assert len(crop) == 4 and crop[2] > crop[0] and crop[3] > crop[1]
