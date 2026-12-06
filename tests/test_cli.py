"""Smoke tests for the unified CLI entrypoints (train, evaluate, benchmark, infer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.cli import benchmark as cli_benchmark
from src.cli import evaluate as cli_evaluate
from src.cli import infer as cli_infer
from src.cli import train as cli_train

SMOKE_YAML = str(
    Path(__file__).resolve().parent.parent / "configs" / "experiments" / "smoke_dummy.yaml"
)


def test_cli_train_eval_benchmark_and_infer_smoke(tmp_path: Path) -> None:
    run_dir = tmp_path / "cli_run"
    assert (
        cli_train.main(
            [
                "--config",
                SMOKE_YAML,
                "--device",
                "cpu",
                "--output-dir",
                str(run_dir),
                "--max-iterations",
                "4",
                "--override",
                "training.validation_interval=4",
                "--override",
                "training.checkpoint.interval=4",
                "--override",
                "data.image_size=[96, 96]",
                "--override",
                "model.input_size=[96, 96]",
            ]
        )
        == 0
    )
    weights = run_dir / "checkpoints" / "final_weights.pth"
    assert weights.is_file()

    eval_out = tmp_path / "eval.json"
    assert (
        cli_evaluate.main(
            [
                "--config",
                SMOKE_YAML,
                "--weights",
                str(weights),
                "--device",
                "cpu",
                "--output",
                str(eval_out),
                "--override",
                "data.image_size=[96, 96]",
            ]
        )
        == 0
    )
    eval_data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert "map" in eval_data

    bench_out = tmp_path / "bench.json"
    assert (
        cli_benchmark.main(
            [
                "--configs",
                SMOKE_YAML,
                "--device",
                "cpu",
                "--warmup-iters",
                "1",
                "--measure-iters",
                "2",
                "--output",
                str(bench_out),
            ]
        )
        == 0
    )
    bench_data = json.loads(bench_out.read_text(encoding="utf-8"))
    assert len(bench_data) == 1
    assert bench_data[0]["timing"]["fps"] > 0

    img_in = tmp_path / "frame.png"
    img_out = tmp_path / "frame_pred.png"
    Image.new("RGB", (96, 96), color=(120, 120, 120)).save(img_in)
    assert (
        cli_infer.main(
            [
                "--config",
                SMOKE_YAML,
                "--weights",
                str(weights),
                "--device",
                "cpu",
                "--input",
                str(img_in),
                "--output",
                str(img_out),
                "--score-thresh",
                "0.0",
            ]
        )
        == 0
    )
    assert img_out.is_file()


def test_evaluate_saves_default_json_and_text_report(tmp_path):
    from src.config import ModelConfig
    from src.detectors import build_detector
    from src.training import save_weights

    weights = save_weights(
        build_detector(ModelConfig(architecture="dummy")), tmp_path / "weights.pth"
    )
    assert (
        cli_evaluate.main(
            [
                "--config",
                SMOKE_YAML,
                "--weights",
                str(weights),
                "--device",
                "cpu",
                "--override",
                f"output_dir={tmp_path.as_posix()}/evaluation",
                "--override",
                "data.image_size=[96, 96]",
            ]
        )
        == 0
    )
    result_path = tmp_path / "evaluation" / "eval_val.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    assert results["split"] == "val"
    assert results["weights"] == str(weights)
    assert results["num_images"] == 6
    assert "per_class" in results
    report = result_path.with_suffix(".report.txt").read_text(encoding="utf-8")
    assert "mAP @[0.50:0.95]" in report and "car" in report


@pytest.mark.parametrize("score", ["nan", "-0.1", "1.1"])
def test_evaluate_rejects_invalid_threshold_before_loading_config(score):
    with pytest.raises(SystemExit) as error:
        cli_evaluate.main(["--config", "missing.yaml", "--score-thresh", score])
    assert error.value.code == 2
