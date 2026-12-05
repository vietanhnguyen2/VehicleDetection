"""CLI entrypoint for standalone evaluation of any detector weights or checkpoint.

Usage:
    uv run python -m src.cli.evaluate --config configs/experiments/smoke_dummy.yaml \
        --weights outputs/exp00_smoke_dummy/checkpoints/final_weights.pth
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from src.config import load_experiment_config
from src.data import build_dataloaders
from src.detectors import build_detector
from src.evaluation import evaluate_detector
from src.training import build_evaluator, load_weights, seed_everything

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a registered vehicle detector.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON experiment config")
    parser.add_argument("--weights", default=None, help="Path to weights or resume checkpoint (.pth)")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Split to evaluate")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, auto)")
    parser.add_argument("--score-thresh", type=float, default=None, help="Override score threshold")
    parser.add_argument("--output", default=None, help="Optional JSON path to write evaluation metrics")
    parser.add_argument("--override", action="append", default=[], help="Dot-path config override")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"device={args.device}")

    config = load_experiment_config(args.config, overrides=overrides)
    seed_everything(config.seed)
    device = config.resolve_device()

    loaders = build_dataloaders(config)
    loader = loaders.test if args.split == "test" else loaders.val
    if loader is None:
        raise ValueError(f"Dataset {config.data.dataset!r} did not provide a {args.split!r} loader")

    model = build_detector(config.model).to(device)
    if args.weights:
        load_weights(model, args.weights, strict=True)
    evaluator = build_evaluator(config)
    results = evaluate_detector(
        model,
        loader,
        evaluator,
        device=device,
        score_thresh=args.score_thresh,
        verbose=True,
        log=logger,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved evaluation metrics to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
