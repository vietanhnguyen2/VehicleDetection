"""Tests for atomic weight and full resume checkpoint persistence."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ModelConfig, OptimizerConfig, SchedulerConfig, TrainingConfig
from src.data import ResumableBatchSampler
from src.detectors import build_detector
from src.training import (
    EarlyStopping,
    build_lr_scheduler,
    build_optimizer,
    load_checkpoint,
    load_weights,
    save_checkpoint,
    save_weights,
)


def test_checkpoint_roundtrip_and_strict_validation(tmp_path: Path) -> None:
    cfg = ModelConfig(architecture="dummy", pretrained=False)
    train_cfg = TrainingConfig(
        max_iterations=20,
        optimizer=OptimizerConfig(name="adamw", lr=1e-3),
        scheduler=SchedulerConfig(name="warmup_cosine", warmup_iters=2),
    )
    model_a = build_detector(cfg)
    opt_a = build_optimizer(model_a, train_cfg.optimizer)
    sched_a = build_lr_scheduler(opt_a, train_cfg)
    sampler_a = ResumableBatchSampler(8, batch_size=2, shuffle=True, seed=42)
    es_a = EarlyStopping(patience=4, min_delta=0.01)
    es_a.update(0.4)
    es_a.update(0.39)

    it = iter(sampler_a)
    next(it)
    sampler_a.mark_batch_complete()

    ckpt_path = tmp_path / "last_checkpoint.pth"
    save_checkpoint(
        model_a,
        opt_a,
        ckpt_path,
        global_step=5,
        best_metric=0.4,
        validation_pending=True,
        scheduler=sched_a,
        sampler=sampler_a,
        early_stopping=es_a,
        metadata={"architecture": "dummy"},
    )

    model_b = build_detector(cfg)
    opt_b = build_optimizer(model_b, train_cfg.optimizer)
    sched_b = build_lr_scheduler(opt_b, train_cfg)
    sampler_b = ResumableBatchSampler(8, batch_size=2, shuffle=True, seed=99)
    es_b = EarlyStopping(patience=4, min_delta=0.01)

    progress = load_checkpoint(
        model_b, opt_b, ckpt_path, scheduler=sched_b, sampler=sampler_b, early_stopping=es_b
    )
    assert progress["global_step"] == 5
    assert progress["best_metric"] == pytest.approx(0.4)
    assert progress["validation_pending"] is True
    assert es_b.bad_validations == 1
    assert sampler_b.state_dict()["next_batch"] == 1
    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(p_a, p_b)

    # Mismatched optimizer must raise before mutating weights.
    wrong_opt = build_optimizer(model_b, OptimizerConfig(name="sgd", lr=1e-3))
    with pytest.raises(ValueError, match="Optimizer mismatch"):
        load_checkpoint(model_b, wrong_opt, ckpt_path, scheduler=sched_b, sampler=sampler_b)

    # Plain weights can be loaded via load_weights, and load_weights also reads resume checkpoints.
    weights_path = tmp_path / "best_weights.pth"
    save_weights(model_a, weights_path)
    model_c = build_detector(cfg)
    load_weights(model_c, weights_path)
    load_weights(model_c, ckpt_path)


def test_checkpoint_restores_random_streams_and_loader_generator(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    generator = torch.Generator().manual_seed(73)
    path = tmp_path / "rng.pth"
    save_checkpoint(model, optimizer, path, global_step=1, loader_generator=generator)
    expected = (
        random.random(),
        np.random.rand(4),
        torch.rand(4),
        torch.rand(4, generator=generator),
    )
    random.seed(991)
    np.random.seed(991)
    torch.manual_seed(991)
    generator.manual_seed(991)
    load_checkpoint(model, optimizer, path, loader_generator=generator)
    assert random.random() == expected[0]
    np.testing.assert_array_equal(np.random.rand(4), expected[1])
    assert torch.equal(torch.rand(4), expected[2])
    assert torch.equal(torch.rand(4, generator=generator), expected[3])


def test_old_checkpoint_without_rng_state_still_loads(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = save_checkpoint(model, optimizer, tmp_path / "old.pth", global_step=3)
    payload = torch.load(path, weights_only=True)
    payload.pop("rng_state", None)
    payload.pop("loader_rng_state", None)
    torch.save(payload, path)
    assert load_checkpoint(model, optimizer, path)["global_step"] == 3
