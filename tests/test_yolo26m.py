"""Check the local YOLO26m recipe with small CPU inputs and random weights."""

from pathlib import Path

import pytest
import torch
from torch import nn

from src.config import EvalConfig, load_experiment_config
from src.detectors import build_detector
from src.evaluation import evaluate_detector
from src.training import Trainer, build_evaluator, build_lr_scheduler, build_optimizer

PRESET = Path(__file__).resolve().parents[1] / "configs/experiments/yolo26m.yaml"


@pytest.fixture
def config():
    return load_experiment_config(PRESET, overrides=["device=cpu"])


def test_yolo26m_batch_norm_and_progressive_loss(config, sample_batch):
    detector = build_detector(config.model)
    norms = [m for m in detector.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms and all(m.eps == 1e-3 and m.momentum == 0.03 for m in norms)
    for done, total, weight in [(0, 1, 0.8), (0, 5, 0.8), (4, 5, 0.1), (5, 5, 0.1), (2, 5, 0.45)]:
        detector.set_training_progress(done, total)
        assert detector.one_to_many_weight == pytest.approx(weight)

    output = detector.compute_loss(*sample_batch)
    assert output.metrics == pytest.approx({"one2many_weight": 0.45, "one2one_weight": 0.55})

    def branch(name):
        return sum(
            gain * output.losses[f"{name}/{term}"]
            for term, gain in (("box", 7.5), ("classification", 0.5), ("distance", 1.5))
        )

    expected = 0.45 * branch("one2many") + 0.55 * branch("one2one")
    torch.testing.assert_close(output.total_loss, expected)
    output.total_loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in detector.parameters())


def test_musgd_parameter_groups_and_schedule(config):
    pytest.importorskip("ultralytics.optim.muon")
    detector = build_detector(config.model)
    options = config.training.optimizer
    assert options.name == "musgd"
    options.backbone_lr = 0.0002
    detector.model.backbone.stem[0].requires_grad_(False)
    opt = build_optimizer(detector, options)
    assert (opt.muon, opt.sgd) == (0.2, 1.0)
    groups = {p: group for group in opt.param_groups for p in group["params"]}
    assert sum(len(g["params"]) for g in opt.param_groups) == len(groups)
    assert set(groups) == {p for p in detector.parameters() if p.requires_grad}
    build_lr_scheduler(opt, config.training)
    for name, param in detector.named_parameters():
        if not param.requires_grad:
            continue
        group = groups[param]
        lr = options.backbone_lr if "backbone" in name else options.lr
        if ".class_layers." in name:
            lr *= 3
        assert group["initial_lr"] == pytest.approx(lr)
        assert group["lr"] == pytest.approx(lr * config.training.scheduler.warmup_factor)
        assert group["nesterov"] is True
        assert group["use_muon"] == (param.ndim == 4)
        assert group["weight_decay"] == (options.weight_decay if param.ndim == 4 else 0.0)


def test_musgd_resume_uses_completed_steps(config, tmp_path, sample_batch):
    pytest.importorskip("ultralytics.optim.muon")
    config.output_dir = str(tmp_path)
    config.training.max_iterations = 3
    config.training.logging.plot_file = None
    config.training.logging.log_interval = 1
    config.training.checkpoint.save_final = False

    def make_trainer():
        model = build_detector(config.model)
        # Keep the CPU optimizer step small while exercising both Muon and plain updates.
        model.requires_grad_(False)
        model.model.head.one_to_one.class_layers[0][-1].requires_grad_(True)
        return Trainer(model, [sample_batch], config)

    trainer = make_trainer()
    trainer.train(max_iterations=1)
    assert trainer.history.records[0]["metrics"]["one2many_weight"] == pytest.approx(0.8)
    resumed = make_trainer()
    resumed.resume(tmp_path / "checkpoints/last_checkpoint.pth")
    assert resumed.global_step == 1 and len(resumed.optimizer.state) == 2
    resumed.train()
    assert resumed.history.records[1]["metrics"]["one2many_weight"] == pytest.approx(0.45)
    assert resumed.history.records[-1]["metrics"]["one2many_weight"] == pytest.approx(0.1)
    assert resumed.history.records[-1]["metrics"]["one2one_weight"] == pytest.approx(0.9)


def test_validation_confidence_is_independent_of_inference(config, sample_batch, monkeypatch):
    assert config.model.score_thresh == 0.25
    assert config.evaluation.score_thresh == 0.001
    assert config.evaluation.max_detections == config.model.detections_per_img == 100
    model = build_detector(config.model)
    evaluator = build_evaluator(config)
    calls = []
    predict = model.predict

    def record(images, *, score_thresh):
        calls.append(score_thresh)
        return predict(images, score_thresh=score_thresh)

    monkeypatch.setattr(model, "predict", record)
    for override, expected in [(None, 0.001), (0.0, 0.0), (0.2, 0.2)]:
        result = evaluate_detector(model, [sample_batch], evaluator, score_thresh=override, verbose=False)
        assert calls[-1] == result["score_thresh"] == expected
    assert config.model.score_thresh == 0.25
    assert EvalConfig().score_thresh is None
    with pytest.raises(ValueError, match="score_thresh"):
        EvalConfig(score_thresh=1.01)
