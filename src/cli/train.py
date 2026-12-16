"""CLI entrypoint for training or resuming any registered object detector.

Usage:
    uv run python -m src.cli.train --config configs/experiments/smoke_dummy.yaml
    uv run python -m src.cli.train --config configs/experiments/fcos_r50_fpn.yaml \
        --override data.dataset=dummy --override model.pretrained=false --max-iterations 4
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from typing import Sequence

from src.config import load_experiment_config
from src.detectors import build_detector
from src.detectors.faster_rcnn_local import LOCAL_FASTER_RCNN_VARIANT
from src.training import build_training, configure_training_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a registered vehicle detector.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON experiment config")
    parser.add_argument("--resume", default=None, help="Path to last_checkpoint.pth to resume")
    parser.add_argument("--max-iterations", type=int, default=None, help="Override absolute target iterations")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, cuda:0, auto)")
    parser.add_argument("--output-dir", default=None, help="Override run output directory")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-path config override (repeatable), e.g. --override training.optimizer.lr=0.001",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = list(args.override)
    if args.max_iterations is not None:
        overrides.append(f"training.max_iterations={args.max_iterations}")
    if args.device is not None:
        overrides.append(f"device={args.device}")
    if args.output_dir is not None:
        overrides.append(f"output_dir={args.output_dir}")
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")

    config = load_experiment_config(args.config, overrides=overrides)
    log_path = configure_training_logging(config.output_dir)
    logger.info("Logging run to %s", log_path)

    model = None
    is_local_faster_rcnn = (
        config.model.architecture == "faster_rcnn"
        and config.model.variant.lower() == LOCAL_FASTER_RCNN_VARIANT
    )
    if args.resume and (
        config.model.architecture in {"fcos", "retinanet", "yolo26m"} or is_local_faster_rcnn
    ):
        # Restore all parameters from the checkpoint without loading external backbone weights.
        model = build_detector(replace(config.model, pretrained_backbone=False))
    trainer = build_training(config, model=model, log=logger)
    if args.resume:
        trainer.resume(args.resume)
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
