"""Tests for the trained-model benchmark (mAP + params + per-image latency)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.cli.compare import main as compare_main
from src.config import load_experiment_config, save_experiment_config
from src.detectors import build_detector
from src.evaluation.model_benchmark import (
    RunSpec,
    discover_runs,
    failed_result,
    format_comparison_markdown,
    latency_stats,
)
from tests.test_soict import _create_mini_soict

ROOT = Path(__file__).resolve().parents[1]


def _save_run(run_dir: Path, *, experiment_id: str, data_root: Path) -> Path:
    config = load_experiment_config(
        ROOT / "configs/experiments/fcos_r50_fpn_soict.yaml",
        overrides=[
            f"experiment_id={experiment_id}",
            f"data.root={data_root.as_posix()}",
            "model.pretrained_backbone=false",
        ],
    )
    save_experiment_config(config, run_dir / "resolved_config.json")
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.save(build_detector(config.model).state_dict(), run_dir / "checkpoints" / "best_weights.pth")
    return run_dir


def test_latency_stats_percentiles_and_fps() -> None:
    stats = latency_stats([10.0] * 98 + [20.0, 40.0])
    assert stats["num_timed_images"] == 100
    assert stats["latency_p50_ms"] == pytest.approx(10.0)
    assert stats["latency_p99_ms"] > stats["latency_p95_ms"]
    assert stats["fps_mean"] == pytest.approx(1000.0 / stats["latency_mean_ms"], rel=1e-3)
    with pytest.raises(ValueError):
        latency_stats([])


def test_discover_runs_names_duplicates_by_upload_folder(tmp_path: Path) -> None:
    for upload in ("upload_a", "upload_b"):
        run_dir = tmp_path / upload / "outputs" / "exp"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "resolved_config.json").write_text(json.dumps({"experiment_id": "exp02"}))
        (run_dir / "checkpoints" / "final_weights.pth").write_bytes(b"")
    # A folder with a config but no weights is skipped.
    (tmp_path / "upload_c").mkdir()
    (tmp_path / "upload_c" / "resolved_config.json").write_text(json.dumps({"experiment_id": "x"}))

    runs = discover_runs(tmp_path)
    assert [r.name for r in runs] == ["exp02@upload_a", "exp02@upload_b"]
    assert all(r.weights_path.name == "final_weights.pth" for r in runs)


def test_failed_result_marks_oom_and_table_shows_it() -> None:
    run = RunSpec("big_model", Path("c.json"), Path("w.pth"))
    result = failed_result(run, torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate"))
    assert result["status"] == "oom"
    assert "| big_model | OOM |" in format_comparison_markdown([result])


def test_compare_cli_end_to_end_on_mini_soict(tmp_path: Path) -> None:
    data_root = _create_mini_soict(tmp_path / "soict")
    runs_root = tmp_path / "inputs"
    _save_run(runs_root / "fcos_upload" / "outputs" / "exp02", experiment_id="exp02_fcos", data_root=Path("/missing"))
    out_dir = tmp_path / "bench"

    argv = [
        "--runs-root", str(runs_root),
        "--data-root", f"soict={data_root}",
        "--split", "val",
        "--warmup-iters", "1",
        "--device", "cpu",
        "--no-flops",
        "--output-dir", str(out_dir),
    ]
    assert compare_main(argv) == 0

    summary = json.loads((out_dir / "summary.json").read_text())
    assert len(summary) == 1
    result = summary[0]
    assert result["status"] == "ok"
    assert result["name"] == "exp02_fcos"
    assert result["num_images"] == 2
    assert result["timing"]["num_timed_images"] == 2
    assert result["params"]["total_params"] > 1_000_000
    assert "map_50" in result["metrics"]
    per_run = json.loads((out_dir / "runs" / "exp02_fcos.json").read_text())
    assert len(per_run["latencies_ms"]) == 2
    assert "mAP@0.5" in (out_dir / "summary.md").read_text()
    assert (out_dir / "summary.csv").read_text().startswith("name,architecture,dataset")

    # Resuming reuses the finished run instead of re-running it.
    assert compare_main([*argv, "--skip-existing"]) == 0


def test_evaluate_with_timing_respects_evaluator_score_thresh(monkeypatch, sample_batch) -> None:
    from src.config import ModelConfig
    from src.evaluation.metrics import DetectionEvaluator
    from src.evaluation.model_benchmark import evaluate_with_timing

    model = build_detector(
        ModelConfig(
            architecture="yolo26m",
            variant="m",
            pretrained=False,
            pretrained_backbone=False,
            score_thresh=0.25,
        )
    ).eval()
    evaluator = DetectionEvaluator(
        class_names=model.class_names, backend="simple", score_thresh=0.001
    )

    seen_thresholds: list[float | None] = []
    original_predict = model.predict

    def spy_predict(images, *, score_thresh=None):
        seen_thresholds.append(score_thresh)
        return original_predict(images, score_thresh=score_thresh)

    monkeypatch.setattr(model, "predict", spy_predict)
    images, targets = sample_batch
    loader = [([images[0]], [targets[0]])]
    metrics, latencies = evaluate_with_timing(
        model, loader, evaluator, device=torch.device("cpu"), warmup_iters=2
    )
    assert len(latencies) == 1
    assert seen_thresholds == [0.001, 0.001, 0.001]
    assert metrics["score_thresh"] == pytest.approx(0.001)
