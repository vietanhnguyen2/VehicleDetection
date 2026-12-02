"""End-to-end tests for Trainer lifecycle, resume, validation_pending, early stopping, and Predictor."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.inference import DetectorPredictor
from src.training import build_training


def test_trainer_train_resume_artifacts_and_predictor(smoke_config) -> None:
    trainer = build_training(smoke_config)
    summary = trainer.train()
    assert trainer.global_step == 6
    assert trainer.stop_reason == "max_iterations"
    assert "total" in summary

    out_dir = Path(smoke_config.output_dir)
    assert (out_dir / "resolved_config.json").is_file()
    assert (out_dir / "training_history.jsonl").is_file()
    assert (out_dir / "training_timing.json").is_file()
    assert (out_dir / "run_summary.json").is_file()
    ckpt_path = out_dir / "checkpoints" / "last_checkpoint.pth"
    final_weights = out_dir / "checkpoints" / "final_weights.pth"
    assert ckpt_path.is_file()
    assert final_weights.is_file()

    # Resume in a brand-new Trainer instance to step 10.
    smoke_config.training.max_iterations = 10
    resumed = build_training(smoke_config)
    progress = resumed.resume(ckpt_path)
    assert progress["global_step"] == 6
    resumed.train()
    assert resumed.global_step == 10

    # Verify history has no duplicate (event, global_step) entries.
    rows = [
        json.loads(line)
        for line in (out_dir / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    keys = [(row["event"], row["global_step"]) for row in rows]
    assert len(keys) == len(set(keys))

    # Verify DetectorPredictor loads weights and runs single image + sequence inference.
    predictor = DetectorPredictor.from_config(smoke_config, weights_path=final_weights, device="cpu")
    img = Image.new("RGB", (128, 128), color=(40, 80, 120))
    annotated, pred = predictor.predict_image(img, score_thresh=0.0)
    assert annotated.size == (128, 128)
    assert len(pred.boxes) > 0
    seq_preds = predictor.predict_sequence([img, img], score_thresh=0.0, batch_size=2)
    assert len(seq_preds) == 2


def test_validation_pending_recovery_on_resume(smoke_config) -> None:
    trainer = build_training(smoke_config)
    trainer.train_one_step()
    trainer.validation_pending = True
    ckpt_path = trainer._save_resume_checkpoint()
    assert ckpt_path is not None

    recovered = build_training(smoke_config)
    recovered.resume(ckpt_path)
    assert recovered.validation_pending is True
    # Calling train(max_iterations=1) should run the pending validation without extra optimizer steps.
    recovered.train(max_iterations=1)
    assert recovered.global_step == 1
    assert recovered.validation_pending is False
    assert len(recovered.validation_history) == 1


def test_early_stopping_stops_training_early(smoke_config) -> None:
    smoke_config.training.max_iterations = 20
    smoke_config.training.validation_interval = 2
    smoke_config.training.early_stopping.patience = 2
    smoke_config.training.early_stopping.min_delta = 10.0  # Force non-improvement after check 1

    trainer = build_training(smoke_config)
    trainer.train()
    assert trainer.stop_reason == "early_stopping"
    assert trainer.global_step == 6  # check 1 sets best, checks 2 & 3 trigger patience=2
