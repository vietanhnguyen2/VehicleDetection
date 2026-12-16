"""Mock data + mock detector so the GUI runs without a dataset or trained weights.

`generate_mock_data()` draws synthetic top-down road frames for the four approaches
and saves the true boxes to `annotations.json` in each folder. `MockPredictor`
replays those boxes and exposes the same `predict_image()` as DetectorPredictor,
so swapping in a real model later only means dropping `--mock` and passing
`--config/--weights` to the server.

Usage:
    python -m src.gui.mock --out data/mock
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageDraw

from src.data.contracts import DetectionPrediction
from src.traffic import DIRECTIONS

WIDTH, HEIGHT = 960, 540
ANNOTATION_FILE = "annotations.json"
CLASS_NAMES = ("car", "bus", "van", "others")
# (label, width, length, fill colour, spawn weight)
VEHICLES = (
    (0, 46, 80, "#d9d9d9", 0.7),
    (1, 60, 190, "#e0a030", 0.1),
    (2, 52, 110, "#6f8fd0", 0.2),
)
LANES_X = (330, 420, 540, 630)  # lane centres; all traffic drives top -> bottom
# Arrival rate (vehicles/second over all lanes) at the start and end of the clip.
# North-South is clearly busier than East-West so the planned greens differ.
DEMAND = {"north": (1.8, 1.4), "south": (1.0, 1.0), "east": (0.4, 0.6), "west": (0.6, 0.8)}


def _background() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), "#3f6b3a")  # grass
    draw = ImageDraw.Draw(img)
    draw.rectangle((280, 0, 680, HEIGHT), fill="#4a4d52")  # road
    for x in (375, 480, 585):  # dashed lane lines (one-way road, 4 lanes)
        for y in range(0, HEIGHT, 60):
            draw.rectangle((x - 2, y, x + 2, y + 30), fill="#e8e8e8")
    return img


def _simulate(direction: str, num_frames: int, fps: float, rng: random.Random) -> list[list]:
    """Return per-frame box rows [x1, y1, x2, y2, label, score] for one approach."""
    start, end = DEMAND[direction]
    speed = 140.0 / fps  # pixels per frame
    vehicles: list[dict] = []
    frames = []
    warmup = int(HEIGHT / speed) + 1  # pre-fill the road so frame 0 is not empty
    for i in range(-warmup, num_frames):
        rate = start + (end - start) * max(i, 0) / max(num_frames - 1, 1)
        if rng.random() < rate / fps:
            lane = rng.choice(LANES_X)
            label, w, length, colour, _ = rng.choices(VEHICLES, [v[4] for v in VEHICLES])[0]
            # Skip if the lane entrance is still occupied (no overlapping spawns)
            if all(v["x"] != lane or v["y"] > 20 for v in vehicles):
                vehicles.append(
                    {
                        "x": lane,
                        "y": -length,
                        "w": w,
                        "len": length,
                        "label": label,
                        "colour": colour,
                        "score": round(rng.uniform(0.6, 0.99), 3),
                    }
                )
        for v in vehicles:
            v["y"] += speed  # same speed for all, so vehicles never catch up and overlap
        vehicles = [v for v in vehicles if v["y"] < HEIGHT]
        rows = []
        for v in vehicles:
            x1, y1 = v["x"] - v["w"] / 2, max(0.0, v["y"])
            x2, y2 = v["x"] + v["w"] / 2, min(HEIGHT, v["y"] + v["len"])
            if y2 - y1 >= 8:  # only count vehicles visibly in frame
                rows.append(
                    [x1, round(y1, 1), x2, round(y2, 1), v["label"], v["score"], v["colour"]]
                )
        if i >= 0:
            frames.append(rows)
    return frames


def generate_mock_data(
    out_dir: str | Path, *, num_frames: int = 600, fps: float = 10.0, seed: int = 0
) -> Path:
    """Write `<out>/<direction>/frame_XXXXX.jpg` plus `annotations.json` per approach."""
    out = Path(out_dir)
    background = _background()
    for k, direction in enumerate(DIRECTIONS):
        folder = out / direction
        folder.mkdir(parents=True, exist_ok=True)
        annotations = {}
        for i, rows in enumerate(_simulate(direction, num_frames, fps, random.Random(seed + k))):
            img = background.copy()
            draw = ImageDraw.Draw(img)
            for x1, y1, x2, y2, *_, colour in rows:
                draw.rounded_rectangle((x1, y1, x2, y2), radius=6, fill=colour, outline="#111")
            name = f"frame_{i:05d}.jpg"
            img.save(folder / name, quality=85)
            annotations[name] = [row[:6] for row in rows]
        (folder / ANNOTATION_FILE).write_text(json.dumps(annotations), encoding="utf-8")
    return out


class MockPredictor:
    """Stand-in detector replaying `annotations.json` next to each mock frame."""

    def __init__(self, class_names: Sequence[str] = CLASS_NAMES) -> None:
        self.class_names = list(class_names)
        self.device = "mock"
        self._cache: dict[Path, dict] = {}

    def predict_image(
        self, image: Image.Image, *, score_thresh: float | None = None
    ) -> tuple[Image.Image, DetectionPrediction]:
        rows = []
        path = image.info.get("path")  # set by pipeline.iter_frames for frame folders
        if path:
            file = Path(path)
            ann_file = file.parent / ANNOTATION_FILE
            if ann_file not in self._cache:
                self._cache[ann_file] = (
                    json.loads(ann_file.read_text(encoding="utf-8")) if ann_file.is_file() else {}
                )
            rows = self._cache[ann_file].get(file.name, [])
        rows = [r for r in rows if score_thresh is None or r[5] >= score_thresh]
        prediction = DetectionPrediction(
            boxes=torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4),
            scores=torch.tensor([r[5] for r in rows], dtype=torch.float32),
            labels=torch.tensor([int(r[4]) for r in rows], dtype=torch.int64),
        )
        return image, prediction


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate mock traffic frames for the GUI")
    parser.add_argument("--out", default="data/mock")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = generate_mock_data(args.out, num_frames=args.frames, fps=args.fps, seed=args.seed)
    print(f"Mock frames written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
