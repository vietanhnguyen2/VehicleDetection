"""Detection + signal pipeline behind the GUI demo (no HTTP code here).

Each approach (north/south/east/west) gets one source: a folder of frames
(e.g. UA-DETRAC `MVI_xxxxx/`) or a video file (needs OpenCV). Frames are
sampled with a stride and run through any registered detector. The average
vehicle count per frame of each approach sets the timings of the next cycle.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Iterator, Mapping

from PIL import Image

from src.gui.mock import MockPredictor
from src.inference.predictor import DetectorPredictor
from src.traffic import DIRECTIONS, SignalTiming, plan_cycle

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_frames(source: str | Path, stride: int, max_frames: int) -> Iterator[Image.Image]:
    """Yield every `stride`-th RGB frame from a frame folder or video, up to `max_frames`."""
    if stride <= 0 or max_frames <= 0:
        raise ValueError("stride and max_frames must be positive")
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError(f"No image frames found in {path}")
        for file in files[::stride][:max_frames]:
            with Image.open(file) as img:
                rgb = img.convert("RGB")
            rgb.info["path"] = str(file)  # lets MockPredictor find its stored boxes
            yield rgb
        return
    if not path.is_file():
        raise FileNotFoundError(f"Source not found: {path}")
    try:
        import cv2  # optional: only needed for video files
    except ImportError as exc:
        raise RuntimeError("Reading video files needs opencv-python; use a frame folder") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    index = yielded = 0
    try:
        while yielded < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                yielded += 1
            index += 1
    finally:
        capture.release()


def encode_jpeg(image: Image.Image, quality: int = 80) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def detect_source(
    predictor: DetectorPredictor | MockPredictor,
    source: str | Path,
    *,
    stride: int,
    max_frames: int,
    score_thresh: float | None,
) -> dict:
    """Detect every sampled frame; keep JPEG bytes for the browser to replay."""
    frames: list[bytes] = []
    detections: list[list[list[float]]] = []
    size = (0, 0)
    for image in iter_frames(source, stride, max_frames):
        size = image.size
        _, pred = predictor.predict_image(image, score_thresh=score_thresh)
        # One row per box: x1, y1, x2, y2, label, score
        rows = [
            [round(v, 1) for v in box] + [int(label), round(float(score), 3)]
            for box, label, score in zip(
                pred.boxes.tolist(), pred.labels.tolist(), pred.scores.tolist()
            )
        ]
        detections.append(rows)
        frames.append(encode_jpeg(image))
    return {
        "frames": frames,
        "detections": detections,
        "counts": [len(rows) for rows in detections],
        "width": size[0],
        "height": size[1],
    }


def average_counts(counts: Mapping[str, list[int]]) -> dict[str, float]:
    """Mean vehicles per processed frame; an approach without frames counts as 0."""
    return {d: sum(counts[d]) / len(counts[d]) if counts.get(d) else 0.0 for d in DIRECTIONS}


def run_pipeline(
    predictor: DetectorPredictor | MockPredictor,
    sources: Mapping[str, str],
    *,
    stride: int,
    max_frames: int,
    fps: float,
    timing: SignalTiming,
    score_thresh: float | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Detect all four approaches, average their counts and plan the next cycle."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    unknown = set(sources) - set(DIRECTIONS)
    if unknown:
        raise ValueError(f"Unknown direction(s): {sorted(unknown)}")
    results: dict[str, dict] = {}
    warnings: dict[str, str] = {}
    for d in DIRECTIONS:
        source = (sources.get(d) or "").strip()
        if not source:
            continue  # approach without a camera: treated as 0 vehicles
        if on_progress:
            on_progress(d)
        try:
            results[d] = detect_source(
                predictor, source, stride=stride, max_frames=max_frames, score_thresh=score_thresh
            )
        except (FileNotFoundError, ValueError) as exc:
            # A bad source only disables that approach; the others still run
            warnings[d] = str(exc)
    if not results:
        raise ValueError(
            "No usable source: " + "; ".join(warnings.values())
            if warnings
            else "Enter at least one frame folder or video"
        )
    averages = average_counts({d: r["counts"] for d, r in results.items()})
    return {
        "directions": results,
        "warnings": warnings,
        "dt": stride / fps,  # seconds between processed frames, for playback
        "averages": {d: round(v, 2) for d, v in averages.items()},
        "plan": plan_cycle(averages, timing),
    }
