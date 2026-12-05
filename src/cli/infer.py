"""CLI entrypoint for single-image or frame-folder inference using any registered detector.

Usage:
    uv run python -m src.cli.infer --config configs/experiments/smoke_dummy.yaml \
        --input path/to/frame.jpg --output outputs/pred.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from PIL import Image

from src.config import load_experiment_config
from src.inference import DetectorPredictor, draw_detections

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run detector inference on an image or frame folder."
    )
    parser.add_argument("--config", required=True, help="Path to YAML/JSON experiment config")
    parser.add_argument("--input", required=True, help="Input image path or directory of frames")
    parser.add_argument("--output", required=True, help="Output image path or output directory")
    parser.add_argument(
        "--weights", default=None, help="Optional weights or resume checkpoint (.pth)"
    )
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, auto)")
    parser.add_argument(
        "--score-thresh", type=float, default=None, help="Override confidence threshold"
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Images per inference batch")
    parser.add_argument("--override", action="append", default=[], help="Dot-path config override")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer")
    if args.score_thresh is not None and not 0 <= args.score_thresh <= 1:
        parser.error("--score-thresh must be between 0 and 1")

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different paths")
    if input_path.is_dir():
        frame_paths = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not frame_paths:
            raise ValueError(f"No image frames found in {input_path}")
    elif input_path.suffix.lower() not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported input image: {input_path}")

    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"device={args.device}")

    config = load_experiment_config(args.config, overrides=overrides)
    predictor = DetectorPredictor.from_config(config, weights_path=args.weights)

    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(frame_paths), args.batch_size):
            batch_paths = frame_paths[start : start + args.batch_size]
            frames = []
            try:
                for path in batch_paths:
                    with Image.open(path) as source:
                        frames.append(source.convert("RGB"))
                predictions = predictor.predict_sequence(
                    frames,
                    score_thresh=args.score_thresh,
                    batch_size=args.batch_size,
                )
                for frame_path, frame, pred in zip(batch_paths, frames, predictions):
                    with draw_detections(frame, pred, predictor.model.class_names) as annotated:
                        annotated.save(output_path / frame_path.name)
            finally:
                # Release this batch before reading the next set of images.
                for frame in frames:
                    frame.close()
        print(f"Processed {len(frame_paths)} frames into {output_path}")
    else:
        with Image.open(input_path) as source:
            image = source.convert("RGB")
        annotated, prediction = predictor.predict_image(image, score_thresh=args.score_thresh)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with annotated:
            annotated.save(output_path)
        print(f"Saved {len(prediction.boxes)} detections to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
