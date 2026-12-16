"""Tests for the trained-model benchmark (mAP + params + per-image latency)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.cli.compare import _strip_options, _worker_env_and_device, assign_runs
from src.cli.compare import main as compare_main
from src.config import load_experiment_config, save_experiment_config
from src.detectors import build_detector
from src.evaluation.model_benchmark import (
    RunSpec,
    discover_runs,
    evaluate_with_timing,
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

    assert per_run["hardware"]["cudnn_benchmark"] is False
    assert "cudnn.benchmark=off" in (out_dir / "summary.md").read_text()

    # Resuming reuses the finished run instead of re-running it.
    assert compare_main([*argv, "--skip-existing"]) == 0

    # --cudnn-benchmark is applied before timing and recorded with the run.
    bench_dir = tmp_path / "bench_cudnn"
    argv_cudnn = [*argv[:-1], str(bench_dir), "--cudnn-benchmark"]
    try:
        assert compare_main(argv_cudnn) == 0
        per_run = json.loads((bench_dir / "runs" / "exp02_fcos.json").read_text())
        assert per_run["hardware"]["cudnn_benchmark"] is True
        assert "cudnn.benchmark=on" in (bench_dir / "summary.md").read_text()
    finally:
        torch.backends.cudnn.benchmark = False


def test_evaluate_with_timing_respects_evaluator_score_thresh(monkeypatch, sample_batch) -> None:
    from src.config import ModelConfig
    from src.evaluation.metrics import DetectionEvaluator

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

def test_compare_runs_yolo26m_kaggle_run_with_eval_score_thresh(tmp_path: Path) -> None:
    """Mirror the YOLO26m SOICT run uploaded from Kaggle (MuSGD, eval threshold 0.001).

    The saved config points at a COCO backbone file that does not exist here; the
    benchmark must not need it because the trained weights hold every parameter.
    """
    data_root = _create_mini_soict(tmp_path / "soict")
    run_dir = tmp_path / "inputs" / "yolo26m_upload" / "YOLO26m"
    config = load_experiment_config(
        ROOT / "configs/experiments/yolo26m.yaml",
        overrides=[
            "experiment_id=yolo26m_soict_coco_backbone_musgd",
            "data.dataset=soict",
            'model.class_names=["car", "motorbike", "tourist bus", "truck"]',
            'data.root="/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco"',
            'data.split_config=""',
            "data.val_stride=1",
            "data.test_stride=1",
            "data.mask_ignored_on_train=false",
            "evaluation.apply_ignore_regions=false",
            'model.weights="/kaggle/input/missing/yolo26m.pt"',
        ],
    )
    assert config.model.pretrained_backbone is True
    assert config.training.optimizer.name == "musgd"
    assert config.evaluation.score_thresh == pytest.approx(0.001)
    save_experiment_config(config, run_dir / "resolved_config.json")
    (run_dir / "checkpoints").mkdir(parents=True)
    weights_model = build_detector(replace(config.model, pretrained_backbone=False))
    torch.save(weights_model.state_dict(), run_dir / "checkpoints" / "best_weights.pth")

    out_dir = tmp_path / "bench"
    argv = [
        "--runs-root", str(tmp_path / "inputs"),
        "--data-root", f"soict={data_root}",
        "--split", "val",
        "--warmup-iters", "1",
        "--device", "cpu",
        "--no-flops",
        "--output-dir", str(out_dir),
    ]
    assert compare_main(argv) == 0
    result = json.loads((out_dir / "summary.json").read_text())[0]
    assert result["status"] == "ok", result.get("error")
    assert result["architecture"] == "yolo26m"
    assert result["score_thresh"] == pytest.approx(0.001)
    assert result["num_images"] == 2


def test_compare_runs_local_faster_rcnn_kaggle_run(tmp_path: Path) -> None:
    """Mirror the Faster R-CNN SOICT run: local R50-FPN with ImageNet backbone in the config.

    The benchmark forces `pretrained_backbone=false`, so no ImageNet download is needed
    and the trained weights load strictly into the self-implemented network.
    """
    data_root = _create_mini_soict(tmp_path / "soict")
    run_dir = tmp_path / "inputs" / "faster_rcnn_soict" / "outputs" / "faster_rcnn_r50_fpn_imagenet_soict"
    config = load_experiment_config(
        ROOT / "configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml",
        overrides=['data.root="/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco"'],
    )
    assert config.model.variant == "resnet50_fpn_local"
    assert config.model.pretrained_backbone is True
    save_experiment_config(config, run_dir / "resolved_config.json")
    (run_dir / "checkpoints").mkdir(parents=True)
    weights_model = build_detector(replace(config.model, pretrained_backbone=False))
    torch.save(weights_model.state_dict(), run_dir / "checkpoints" / "best_weights.pth")

    out_dir = tmp_path / "bench"
    argv = [
        "--runs-root", str(tmp_path / "inputs"),
        "--data-root", f"soict={data_root}",
        "--split", "val",
        "--warmup-iters", "1",
        "--device", "cpu",
        "--no-flops",
        "--output-dir", str(out_dir),
    ]
    assert compare_main(argv) == 0
    result = json.loads((out_dir / "summary.json").read_text())[0]
    assert result["status"] == "ok", result.get("error")
    assert result["architecture"] == "faster_rcnn"
    assert result["name"] == "faster_rcnn_r50_fpn_imagenet_soict"
    assert result["num_images"] == 2


def test_assign_runs_mixes_datasets_across_workers() -> None:
    runs = [
        ("fcos_ua", "ua_detrac"), ("frcnn_ua", "ua_detrac"), ("retina_ua", "ua_detrac"), ("yolo_ua", "ua_detrac"),
        ("fcos_s", "soict"), ("frcnn_s", "soict"), ("retina_s", "soict"), ("yolo_s", "soict"),
    ]
    groups = assign_runs(runs, 2)
    assert sorted(name for group in groups for name in group) == sorted(name for name, _ in runs)
    for group in groups:
        assert sum(name.endswith("_ua") for name in group) == 2
        assert sum(name.endswith("_s") for name in group) == 2
    assert assign_runs(runs[:1], 3) == [["fcos_ua"], [], []]


def test_strip_options_and_worker_device(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["--runs-root", "r", "--devices", "cuda:0,cuda:1", "--device=cuda:0", "--run-name", "a", "--amp"]
    assert _strip_options(argv, {"--devices", "--device", "--run-name"}) == ["--runs-root", "r", "--amp"]

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    env, device = _worker_env_and_device("cuda:1")
    assert (env["CUDA_VISIBLE_DEVICES"], device) == ("1", "cuda:0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    env, device = _worker_env_and_device("cuda:1")
    assert (env["CUDA_VISIBLE_DEVICES"], device) == ("3", "cuda:0")
    assert _worker_env_and_device("cpu")[1] == "cpu"


def test_compare_devices_splits_runs_between_worker_processes(tmp_path: Path) -> None:
    data_root = _create_mini_soict(tmp_path / "soict")
    runs_root = tmp_path / "inputs"
    for exp in ("exp_a", "exp_b", "exp_a_long"):
        _save_run(runs_root / exp / "outputs" / exp, experiment_id=exp, data_root=Path("/missing"))
    out_dir = tmp_path / "bench"

    argv = [
        "--runs-root", str(runs_root),
        "--data-root", f"soict={data_root}",
        "--split", "val",
        "--warmup-iters", "1",
        "--no-flops",
        "--output-dir", str(out_dir),
        "--devices", "cpu,cpu",
    ]
    assert compare_main(argv) == 0

    summary = json.loads((out_dir / "summary.json").read_text())
    assert [r["name"] for r in summary] == ["exp_a", "exp_a_long", "exp_b"]
    assert all(r["status"] == "ok" for r in summary)
    logs = sorted(p.name for p in out_dir.glob("worker*.log"))
    assert logs == ["worker0_cpu.log", "worker1_cpu.log"]
    worker0 = (out_dir / "worker0_cpu.log").read_text()
    worker1 = (out_dir / "worker1_cpu.log").read_text()
    # --run-name is an exact match: exp_a must not also pull in exp_a_long.
    assert "Run exp_a " in worker0 and "exp_b" in worker0 and "exp_a_long" not in worker0
    assert "exp_a_long" in worker1 and "exp_b" not in worker1
