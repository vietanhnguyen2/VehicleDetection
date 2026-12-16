"""Detection + signal pipeline behind the GUI demo (no HTTP code here).

Each approach (north/south/east/west) gets one source: a folder of frames
(e.g. UA-DETRAC `MVI_xxxxx/`) or a video file (needs OpenCV).

For smooth web playback, `load_clip_source()` loads consecutive frames at full
native FPS so the browser can stream and loop all 4 raw videos immediately while
model inference runs in the background. When `detect_stride > 1`, the detector
runs on keyframes and smoothly interpolates bounding boxes across intermediate
frames so annotated playback stays fluid at native FPS.
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

from PIL import Image

from src.data.contracts import DetectionPrediction
from src.gui.mock import MockPredictor
from src.inference.predictor import DetectorPredictor
from src.traffic import DIRECTIONS, SignalTiming, plan_cycle

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}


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


def encode_jpeg(image: Image.Image, quality: int = 85) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def predict_pil_fast(
    predictor: DetectorPredictor | MockPredictor,
    image: Image.Image,
    *,
    score_thresh: float | None = None,
) -> DetectionPrediction:
    """Run detection on a PIL image without wasting CPU drawing PIL overlays."""
    if isinstance(predictor, DetectorPredictor):
        return predictor.predict_sequence([image], score_thresh=score_thresh, batch_size=1)[0]
    _, pred = predictor.predict_image(image, score_thresh=score_thresh)
    return pred


def _prediction_to_rows(pred: DetectionPrediction) -> list[list[float]]:
    """Serialize one frame's detections as `[x1, y1, x2, y2, label, score]` rows."""
    return [
        [round(float(v), 1) for v in box] + [int(label), round(float(score), 3)]
        for box, label, score in zip(
            pred.boxes.tolist(), pred.labels.tolist(), pred.scores.tolist()
        )
    ]


@dataclass
class ClipSource:
    """Full-FPS frame clip for one intersection approach (folder or decoded video)."""

    direction: str
    source: str
    width: int
    height: int
    fps: float
    frame_paths: tuple[Path, ...] | None = None
    jpeg_frames: tuple[bytes, ...] | None = None
    _jpeg_cache: dict[int, bytes] = field(default_factory=dict, repr=False)

    @property
    def num_frames(self) -> int:
        if self.frame_paths is not None:
            return len(self.frame_paths)
        return len(self.jpeg_frames or ())

    def meta(self) -> dict[str, int | float | str]:
        return {
            "direction": self.direction,
            "num_frames": self.num_frames,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
        }

    def get_jpeg(self, index: int) -> bytes:
        """Return JPEG bytes for frame `index` without redundant re-encoding."""
        if not 0 <= index < self.num_frames:
            raise IndexError(f"Frame index {index} out of range for {self.direction}")
        if self.jpeg_frames is not None:
            return self.jpeg_frames[index]
        assert self.frame_paths is not None
        file = self.frame_paths[index]
        if file.suffix.lower() in JPEG_EXTENSIONS:
            return file.read_bytes()
        cached = self._jpeg_cache.get(index)
        if cached is None:
            with Image.open(file) as img:
                cached = encode_jpeg(img.convert("RGB"))
            self._jpeg_cache[index] = cached
        return cached

    def get_pil(self, index: int) -> Image.Image:
        """Return an RGB PIL image for inference on frame `index`."""
        if not 0 <= index < self.num_frames:
            raise IndexError(f"Frame index {index} out of range for {self.direction}")
        if self.frame_paths is not None:
            file = self.frame_paths[index]
            with Image.open(file) as img:
                rgb = img.convert("RGB")
            rgb.info["path"] = str(file)
            return rgb
        assert self.jpeg_frames is not None
        with Image.open(io.BytesIO(self.jpeg_frames[index])) as img:
            return img.convert("RGB")


def load_clip_source(
    direction: str,
    source: str | Path,
    *,
    max_frames: int,
    fps: float | None = None,
    default_fps: float = 25.0,
) -> ClipSource:
    """Index a frame folder or decode a video file into consecutive full-FPS frames."""
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if fps is not None and fps <= 0:
        raise ValueError("fps must be positive")
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)[
            :max_frames
        ]
        if not files:
            raise ValueError(f"No image frames found in {path}")
        with Image.open(files[0]) as first:
            width, height = first.size
        return ClipSource(
            direction=direction,
            source=str(path),
            width=width,
            height=height,
            fps=float(fps if fps is not None else default_fps),
            frame_paths=tuple(files),
        )
    if not path.is_file():
        raise FileNotFoundError(f"Source not found: {path}")
    try:
        import cv2  # optional: only needed for video files
    except ImportError as exc:
        raise RuntimeError(
            "Reading video files needs opencv-python (pip install opencv-python-headless); "
            "or use a frame folder"
        ) from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    resolved_fps = (
        float(fps)
        if fps is not None
        else (native_fps if 1.0 <= native_fps <= 120.0 else float(default_fps))
    )
    jpegs: list[bytes] = []
    width = height = 0
    try:
        while len(jpegs) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if height == 0:
                height, width = frame.shape[:2]
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok_enc:
                raise ValueError(f"Failed to encode video frame from {path}")
            jpegs.append(buf.tobytes())
    finally:
        capture.release()
    if not jpegs:
        raise ValueError(f"No readable frames found in video: {path}")
    return ClipSource(
        direction=direction,
        source=str(path),
        width=width,
        height=height,
        fps=resolved_fps,
        jpeg_frames=tuple(jpegs),
    )


def load_all_clips(
    sources: Mapping[str, str],
    *,
    max_frames: int,
    fps: float | None = None,
    default_fps: float = 25.0,
) -> tuple[dict[str, ClipSource], dict[str, str]]:
    """Load all configured approach sources; skip bad ones with per-direction warnings."""
    unknown = set(sources) - set(DIRECTIONS)
    if unknown:
        raise ValueError(f"Unknown direction(s): {sorted(unknown)}")
    clips: dict[str, ClipSource] = {}
    warnings: dict[str, str] = {}
    for d in DIRECTIONS:
        raw = (sources.get(d) or "").strip()
        if not raw:
            continue
        try:
            clips[d] = load_clip_source(
                d, raw, max_frames=max_frames, fps=fps, default_fps=default_fps
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            warnings[d] = str(exc)
    return clips, warnings


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _match_boxes(
    rows_a: Sequence[Sequence[float]], rows_b: Sequence[Sequence[float]]
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Greedily match same-class boxes between adjacent keyframes for smooth interpolation."""
    candidates: list[tuple[float, int, int]] = []
    for ia, a in enumerate(rows_a):
        w_a, h_a = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
        cx_a, cy_a = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
        diag_a = math.hypot(w_a, h_a)
        for ib, b in enumerate(rows_b):
            if int(a[4]) != int(b[4]):
                continue
            iou = _box_iou(a, b)
            if iou >= 0.15:
                # Prioritize true IoU overlap over center-proximity fallback
                candidates.append((1.0 + iou, ia, ib))
                continue
            w_b, h_b = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
            size_ratio = (w_a * h_a) / (w_b * h_b)
            if not (0.45 <= size_ratio <= 2.2):
                continue
            cx_b, cy_b = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            dist = math.hypot(cx_a - cx_b, cy_a - cy_b)
            max_diag = max(diag_a, math.hypot(w_b, h_b))
            if dist <= 1.6 * max_diag:
                candidates.append((1.0 - dist / (1.6 * max_diag + 1e-6), ia, ib))
    candidates.sort(key=lambda item: item[0], reverse=True)
    matched: list[tuple[int, int]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for _, ia, ib in candidates:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        matched.append((ia, ib))
    return matched, used_a, used_b


def interpolate_detections(
    keyframe_detections: Mapping[int, list[list[float]]], num_frames: int
) -> list[list[list[float]]]:
    """Produce smooth per-frame boxes across `num_frames` from sparse keyframe detections."""
    if num_frames <= 0:
        return []
    keys = sorted(k for k in keyframe_detections if 0 <= k < num_frames)
    if not keys:
        return [[] for _ in range(num_frames)]
    if len(keys) == num_frames:
        return [keyframe_detections[i] for i in range(num_frames)]

    out: list[list[list[float]]] = [[] for _ in range(num_frames)]
    for k in keys:
        out[k] = keyframe_detections[k]
    for i in range(0, keys[0]):
        out[i] = keyframe_detections[keys[0]]
    for i in range(keys[-1] + 1, num_frames):
        out[i] = keyframe_detections[keys[-1]]

    for k0, k1 in zip(keys, keys[1:]):
        if k1 - k0 <= 1:
            continue
        rows_a = keyframe_detections[k0]
        rows_b = keyframe_detections[k1]
        matched, used_a, used_b = _match_boxes(rows_a, rows_b)
        span = float(k1 - k0)
        for t in range(k0 + 1, k1):
            alpha = (t - k0) / span
            inv = 1.0 - alpha
            frame_rows: list[list[float]] = []
            for ia, ib in matched:
                a, b = rows_a[ia], rows_b[ib]
                frame_rows.append(
                    [
                        round(inv * a[0] + alpha * b[0], 1),
                        round(inv * a[1] + alpha * b[1], 1),
                        round(inv * a[2] + alpha * b[2], 1),
                        round(inv * a[3] + alpha * b[3], 1),
                        int(a[4]),
                        round(inv * a[5] + alpha * b[5], 3),
                    ]
                )
            if alpha < 0.5:
                for ia, a in enumerate(rows_a):
                    if ia not in used_a:
                        frame_rows.append(a)
            else:
                for ib, b in enumerate(rows_b):
                    if ib not in used_b:
                        frame_rows.append(b)
            out[t] = frame_rows
    return out


def compute_running_averages(
    keyframe_indices: Sequence[int], keyframe_counts: Sequence[int], num_frames: int
) -> list[float]:
    """Running average vehicle count per frame, converging to the exact keyframe mean."""
    if num_frames <= 0:
        return []
    if not keyframe_indices:
        return [0.0] * num_frames
    out: list[float] = []
    running_sum = 0
    seen = 0
    ptr = 0
    total_keys = len(keyframe_indices)
    for frame_idx in range(num_frames):
        while ptr < total_keys and keyframe_indices[ptr] <= frame_idx:
            running_sum += keyframe_counts[ptr]
            seen += 1
            ptr += 1
        out.append(round(running_sum / seen, 2) if seen else 0.0)
    return out


def detect_clip(
    predictor: DetectorPredictor | MockPredictor,
    clip: ClipSource,
    *,
    detect_stride: int = 1,
    score_thresh: float | None = None,
    on_frame: Callable[[int, int], None] | None = None,
    frame_delay: float = 0.0,
) -> dict:
    """Detect keyframes of `clip` and interpolate smooth full-FPS bounding boxes."""
    if detect_stride <= 0:
        raise ValueError("detect_stride must be positive")
    n = clip.num_frames
    keyframe_indices = list(range(0, n, detect_stride))
    if n > 0 and keyframe_indices[-1] != n - 1:
        keyframe_indices.append(n - 1)

    keyframe_detections: dict[int, list[list[float]]] = {}
    keyframe_counts: list[int] = []
    total_keys = len(keyframe_indices)
    for step, idx in enumerate(keyframe_indices, start=1):
        pred = predict_pil_fast(predictor, clip.get_pil(idx), score_thresh=score_thresh)
        rows = _prediction_to_rows(pred)
        keyframe_detections[idx] = rows
        keyframe_counts.append(len(rows))
        if frame_delay > 0.0:
            time.sleep(frame_delay)
        if on_frame is not None:
            on_frame(step, total_keys)

    full_detections = interpolate_detections(keyframe_detections, n)
    counts = [len(rows) for rows in full_detections]
    running_averages = compute_running_averages(keyframe_indices, keyframe_counts, n)
    return {
        "detections": full_detections,
        "counts": counts,
        "keyframe_counts": keyframe_counts,
        "running_averages": running_averages,
        "num_frames": n,
        "width": clip.width,
        "height": clip.height,
        "fps": round(clip.fps, 3),
        "detect_stride": detect_stride,
    }


def run_clip_pipeline(
    predictor: DetectorPredictor | MockPredictor,
    clips: Mapping[str, ClipSource],
    *,
    detect_stride: int = 1,
    timing: SignalTiming,
    score_thresh: float | None = None,
    warnings: Mapping[str, str] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
    frame_delay: float = 0.0,
) -> dict:
    """Run inference over preloaded full-FPS clips and compute the adaptive signal plan."""
    if detect_stride <= 0:
        raise ValueError("detect_stride must be positive")
    active_dirs = [d for d in DIRECTIONS if d in clips]
    if not active_dirs:
        warn_map = dict(warnings or {})
        raise ValueError(
            "No usable source: " + "; ".join(warn_map.values())
            if warn_map
            else "Enter at least one frame folder or video"
        )

    def _count_keys(n: int) -> int:
        if n <= 0:
            return 0
        count = (n + detect_stride - 1) // detect_stride
        if (n - 1) % detect_stride != 0:
            count += 1
        return count

    total_steps = sum(_count_keys(clips[d].num_frames) for d in active_dirs)
    completed_steps = 0
    results: dict[str, dict] = {}
    for d in active_dirs:
        clip = clips[d]
        if on_progress is not None:
            on_progress(d, completed_steps, total_steps)

        def _report(done_in_clip: int, _total_in_clip: int, base: int = completed_steps, dir_name: str = d) -> None:
            if on_progress is not None:
                on_progress(dir_name, base + done_in_clip, total_steps)

        res = detect_clip(
            predictor,
            clip,
            detect_stride=detect_stride,
            score_thresh=score_thresh,
            on_frame=_report,
            frame_delay=frame_delay,
        )
        completed_steps += _count_keys(clip.num_frames)
        results[d] = res

    averages = average_counts({d: r["keyframe_counts"] for d, r in results.items()})
    for r in results.values():
        r.pop("keyframe_counts", None)
    return {
        "directions": results,
        "warnings": dict(warnings or {}),
        "averages": {d: round(v, 2) for d, v in averages.items()},
        "plan": plan_cycle(averages, timing),
    }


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
        pred = predict_pil_fast(predictor, image, score_thresh=score_thresh)
        detections.append(_prediction_to_rows(pred))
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
