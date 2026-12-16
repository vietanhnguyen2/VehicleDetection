"""Tests for the registry and currently integrated detector adapters."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.config import ModelConfig, OptimizerConfig
from src.detectors import (
    MODEL_REGISTRY,
    DETRAdapter,
    YOLOAdapter,
    build_detector,
)
from src.detectors.detr import (
    decode_detr_outputs,
    normalized_cxcywh_to_xyxy,
    xyxy_to_normalized_cxcywh,
)
from src.detectors.yolo import letterbox_images, scale_boxes_from_letterbox, targets_to_yolo_batch


def test_registry_contains_integrated_detectors() -> None:
    names = set(MODEL_REGISTRY.names())
    assert {"dummy", "faster_rcnn", "fcos", "retinanet", "detr", "yolo", "yolo26m"}.issubset(names)


def test_registry_builds_local_fcos_detector() -> None:
    from src.detectors.fcos import FCOSDetector
    from src.models.fcos import FCOS

    cfg = ModelConfig(
        architecture="fcos",
        variant="resnet50_fpn",
        pretrained=False,
        pretrained_backbone=False,
    )
    model = build_detector(cfg)
    assert isinstance(model, FCOSDetector)
    assert isinstance(model.network, FCOS)


def test_dummy_adapter_train_backward_and_predict(sample_batch) -> None:
    images, targets = sample_batch
    cfg = ModelConfig(architecture="dummy", variant="tiny", pretrained=False, pretrained_backbone=False)
    model = build_detector(cfg)
    profile = model.model_info()
    assert profile.total_params > 0
    assert profile.trainable_params == profile.total_params

    # Train step with regular targets and an empty-target edge case.
    model.train()
    out = model.compute_loss(images, targets)
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    empty_targets = [
        {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "image_id": 10,
            "original_size": (128, 160),
        }
    ]
    out_empty = model.compute_loss([images[0]], empty_targets)
    assert torch.isfinite(out_empty.total_loss)

    model.eval()
    preds = model.predict(images, score_thresh=0.0)
    assert len(preds) == len(images)
    for pred in preds:
        assert pred.boxes.shape[1] == 4
        assert pred.labels.dtype == torch.int64
        assert bool(((pred.labels >= 0) & (pred.labels < cfg.num_classes)).all().item())


def test_faster_rcnn_adapter_offline_contract(sample_batch) -> None:
    """Exercise the Faster R-CNN adapter without downloading weights."""
    pytest.importorskip("torchvision")
    images, targets = sample_batch
    cfg = ModelConfig(
        architecture="faster_rcnn",
        variant="mobilenet_v3_large_fpn",
        num_classes=4,
        pretrained=False,
        pretrained_backbone=False,
        min_size=128,
        max_size=160,
        score_thresh=0.05,
    )
    model = build_detector(cfg)
    # The detector must normalize once, while retaining its resize/padding.
    normalized, _ = model.detector.transform([torch.full((3, 128, 160), 0.5)], None)
    expected = torch.tensor([(0.5 - 0.485) / 0.229, (0.5 - 0.456) / 0.224, (0.5 - 0.406) / 0.225])
    torch.testing.assert_close(normalized.tensors[0, :, 0, 0], expected)
    model.train()
    step = model.compute_loss(images, targets)
    assert torch.isfinite(step.total_loss)
    assert len(step.losses) >= 2
    step.total_loss.backward()

    model.eval()
    with torch.inference_mode():
        preds = model.predict(images)
    assert len(preds) == len(images)
    for pred in preds:
        assert pred.boxes.ndim == 2 and pred.boxes.shape[1] == 4
        assert pred.labels.dtype == torch.int64
        if len(pred.labels):
            assert int(pred.labels.min()) >= 0
            assert int(pred.labels.max()) < 4


class _MockHFDetr(nn.Module):
    def __init__(self, num_classes: int, *, use_softmax: bool = True) -> None:
        super().__init__()
        self.backbone = nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1)
        out_cls = num_classes + 1 if use_softmax else num_classes
        self.head_cls = nn.Linear(8, 5 * out_cls)
        self.head_box = nn.Linear(8, 5 * 4)
        self.out_cls = out_cls

    def forward(self, pixel_values, pixel_mask=None, labels=None):
        feat = self.backbone(pixel_values).mean(dim=(-2, -1))
        bsz = feat.shape[0]
        logits = self.head_cls(feat).view(bsz, 5, self.out_cls)
        pred_boxes = torch.sigmoid(self.head_box(feat)).view(bsz, 5, 4)
        if labels is not None:
            loss_ce = logits.pow(2).mean()
            loss_bbox = pred_boxes.pow(2).mean()
            return SimpleNamespace(
                loss=loss_ce + loss_bbox,
                loss_dict={"loss_ce": loss_ce, "loss_bbox": loss_bbox},
                logits=logits,
                pred_boxes=pred_boxes,
            )
        return SimpleNamespace(logits=logits, pred_boxes=pred_boxes)


@pytest.mark.parametrize("use_softmax", [True, False])
def test_detr_adapter_contract_and_coordinate_roundtrip(use_softmax: bool, sample_batch) -> None:
    images, targets = sample_batch
    boxes = targets[0]["boxes"]
    norm = xyxy_to_normalized_cxcywh(boxes, height=128, width=160)
    recovered = normalized_cxcywh_to_xyxy(norm, height=128, width=160)
    assert torch.allclose(recovered, boxes, atol=1e-4)

    cfg = ModelConfig(
        architecture="detr",
        variant="mock-detr",
        num_classes=4,
        pretrained=False,
        min_size=128,
        max_size=160,
        score_thresh=0.0,
    )
    adapter = DETRAdapter(cfg, detector=_MockHFDetr(4, use_softmax=use_softmax))

    # Differential backbone LR splits backbone vs head cleanly.
    groups = adapter.get_param_groups(OptimizerConfig(name="adamw", lr=1e-4, backbone_lr=1e-5))
    assert len(groups) == 2
    assert {g["group_name"]: g["lr"] for g in groups} == {"head": 1e-4, "backbone": 1e-5}

    step = adapter.compute_loss(images, targets)
    assert torch.isfinite(step.total_loss)
    assert {"loss_ce", "loss_bbox"} == set(step.losses)
    step.total_loss.backward()

    preds = adapter.predict(images, score_thresh=0.0)
    assert len(preds) == len(images)
    for pred in preds:
        assert pred.labels.dtype == torch.int64
        if len(pred.labels):
            assert int(pred.labels.max()) < 4

    # Verify decode helper directly on high-confidence synthetic logits.
    logits = torch.full((1, 2, 5 if use_softmax else 4), -5.0)
    logits[0, 0, 2] = 5.0
    pred_boxes = torch.tensor([[[0.5, 0.5, 0.25, 0.25], [0.2, 0.2, 0.1, 0.1]]])
    decoded = decode_detr_outputs(
        logits, pred_boxes, [(100, 200)], num_classes=4, score_thresh=0.5, max_detections=10
    )
    assert len(decoded[0].boxes) == 1
    assert int(decoded[0].labels[0]) == 2


class _MockYOLODetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1)

    def loss(self, batch: dict):
        feat = self.conv(batch["img"]).pow(2).mean()
        loss_vec = torch.stack((feat, feat * 0.5, feat * 0.25))
        return loss_vec.sum(), loss_vec.detach()

    def forward(self, batched: torch.Tensor):
        size = float(batched.shape[-1])
        return [
            {
                "boxes": torch.tensor([[10.0, 10.0, size * 0.5, size * 0.5]], device=batched.device),
                "scores": torch.tensor([0.85], device=batched.device),
                "labels": torch.tensor([1], dtype=torch.int64, device=batched.device),
            }
            for _ in range(batched.shape[0])
        ]


def test_yolo_adapter_letterbox_and_contract(sample_batch) -> None:
    images, targets = sample_batch
    batched, meta = letterbox_images(images, target_size=160)
    assert batched.shape == (2, 3, 160, 160)
    yolo_batch = targets_to_yolo_batch(batched, targets, meta)
    assert yolo_batch["bboxes"].shape == (3, 4)

    # Round-trip box scaling through letterbox.
    scale, pad_x, pad_y, orig_h, orig_w = meta[0]
    box = targets[0]["boxes"][:1]
    lb_box = torch.tensor(
        [[box[0, 0] * scale + pad_x, box[0, 1] * scale + pad_y, box[0, 2] * scale + pad_x, box[0, 3] * scale + pad_y]]
    )
    unscaled = scale_boxes_from_letterbox(
        lb_box, scale=scale, pad_x=pad_x, pad_y=pad_y, orig_h=orig_h, orig_w=orig_w
    )
    assert torch.allclose(unscaled, box, atol=1e-4)

    cfg = ModelConfig(
        architecture="yolo",
        variant="mock-yolo",
        num_classes=4,
        pretrained=False,
        extra={"imgsz": 160},
    )
    adapter = YOLOAdapter(cfg, detector=_MockYOLODetector())
    step = adapter.compute_loss(images, targets)
    assert {"loss_box", "loss_cls", "loss_dfl"} == set(step.losses)
    step.total_loss.backward()

    preds = adapter.predict(images, score_thresh=0.1)
    assert len(preds) == len(images)
    assert int(preds[0].labels[0]) == 1
