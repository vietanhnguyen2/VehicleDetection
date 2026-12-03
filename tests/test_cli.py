"""Smoke tests for the unified CLI entrypoints (train, evaluate, benchmark, infer)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.cli import benchmark as cli_benchmark
from src.cli import evaluate as cli_evaluate
from src.cli import infer as cli_infer
from src.cli import train as cli_train

SMOKE_YAML = str(Path(__file__).resolve().parent.parent / "configs" / "experiments" / "smoke_dummy.yaml")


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
