"""CLI entrypoint to benchmark speed, params, and VRAM across one or more models.

Usage:
    uv run python -m src.cli.benchmark --configs configs/experiments/smoke_dummy.yaml
    uv run python -m src.cli.benchmark \
        --configs configs/experiments/faster_rcnn_r50_fpn.yaml configs/experiments/fcos_r50_fpn.yaml \
        --override model.pretrained=false --override model.pretrained_backbone=false \
        --output outputs/benchmarks/report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from src.config import load_experiment_config
from src.detectors import build_detector
from src.evaluation import benchmark_detector, format_benchmark_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark speed, params, and VRAM across detectors.")
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="One or more YAML/JSON experiment configs to benchmark",
    )
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, auto)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override benchmark batch size")
    parser.add_argument("--warmup-iters", type=int, default=None, help="Override warmup iterations")
    parser.add_argument("--measure-iters", type=int, default=None, help="Override measured iterations")
    parser.add_argument("--output", default=None, help="Optional JSON path to save benchmark reports")
    parser.add_argument("--override", action="append", default=[], help="Dot-path config override")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"device={args.device}")
    if args.batch_size is not None:
        overrides.append(f"benchmark.batch_size={args.batch_size}")
    if args.warmup_iters is not None:
        overrides.append(f"benchmark.warmup_iters={args.warmup_iters}")
    if args.measure_iters is not None:
        overrides.append(f"benchmark.measure_iters={args.measure_iters}")

    reports = []
    for cfg_path in args.configs:
        config = load_experiment_config(cfg_path, overrides=overrides)
        model = build_detector(config.model)
        reports.append(benchmark_detector(model, config))

    table = format_benchmark_markdown(reports)
    print(table)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
