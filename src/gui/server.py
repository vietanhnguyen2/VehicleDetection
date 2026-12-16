"""Local web GUI for the adaptive traffic light demo (stdlib HTTP server).

Usage:
    python -m src.gui.server --mock            # synthetic data, no dataset/weights needed
    python -m src.gui.server --config configs/experiments/yolo26m.yaml \
        --weights checkpoints/yolo26m-ua-detrac-musgd.pth --device cuda \
        --north <frame folder or video> --south ... --east ... --west ...
then open http://127.0.0.1:8000

Flow:
1. On page load, raw frames of all 4 sources stream immediately and loop smoothly.
2. At the same time, the browser triggers background GPU/CPU inference via
   `POST /api/inference/start` and polls `GET /api/inference/status`.
3. Once inference completes, a centered "Process" button appears over the 4 looping
   videos. Clicking it plays the 4 smooth full-FPS detected videos with live
   bounding boxes and running average vehicle counts, followed by the final
   4-way crossroads signal simulation and traffic summary.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from src.config import load_experiment_config
from src.gui.mock import MockPredictor, generate_mock_data
from src.gui.pipeline import (
    ClipSource,
    load_all_clips,
    run_clip_pipeline,
)
from src.inference.predictor import DetectorPredictor
from src.traffic import DIRECTIONS, SignalTiming, timing_from_dict

STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


class DemoState:
    """Holds the loaded detector, pre-indexed full-FPS clips, and background job state."""

    def __init__(
        self,
        predictor: DetectorPredictor | MockPredictor,
        info: dict,
        defaults: dict,
        *,
        clips: dict[str, ClipSource] | None = None,
        warnings: dict[str, str] | None = None,
        mock_delay: float = 0.0,
    ) -> None:
        self.predictor = predictor
        self.info = info
        self.defaults = defaults
        self.session_id = uuid.uuid4().hex[:10]
        self.mock_delay = max(0.0, float(mock_delay))
        if clips is None:
            loaded_clips, loaded_warnings = load_all_clips(
                defaults["sources"],
                max_frames=int(defaults["max_frames"]),
                fps=defaults.get("fps_override"),
                default_fps=float(defaults["fps"]),
            )
            self.clips = loaded_clips
            self.warnings = loaded_warnings
        else:
            self.clips = dict(clips)
            self.warnings = dict(warnings or {})

        self.infer_lock = threading.Lock()
        self.job_lock = threading.Lock()
        self._job: dict = self._empty_job()

    @staticmethod
    def _empty_job() -> dict:
        return {
            "status": "idle",  # idle | running | done | error
            "progress": 0.0,
            "completed_frames": 0,
            "total_frames": 0,
            "current_direction": None,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "error": None,
            "result": None,
        }

    def clips_meta(self) -> dict[str, dict]:
        return {d: clip.meta() for d, clip in self.clips.items()}

    def job_status(self) -> dict:
        with self.job_lock:
            j = self._job
            elapsed = j["elapsed_sec"]
            if j["status"] == "running" and j["started_at"] is not None:
                elapsed = time.perf_counter() - j["started_at"]
            return {
                "status": j["status"],
                "progress": round(float(j["progress"]), 4),
                "completed_frames": int(j["completed_frames"]),
                "total_frames": int(j["total_frames"]),
                "current_direction": j["current_direction"],
                "elapsed_sec": round(float(elapsed), 2),
                "error": j["error"],
            }

    def job_result(self) -> dict | None:
        with self.job_lock:
            return self._job["result"]

    def _run_inference_job(self, body: dict) -> None:
        stride = int(body.get("stride", self.defaults["stride"]))
        thresh = body.get("score_thresh", self.defaults["score_thresh"])
        timing = timing_from_dict(body.get("timing"))
        start_time = time.perf_counter()

        active_dirs = [d for d in DIRECTIONS if d in self.clips]
        total_keys = 0
        for d in active_dirs:
            n = self.clips[d].num_frames
            if n > 0:
                total_keys += (n + stride - 1) // stride + (1 if (n - 1) % stride != 0 else 0)

        frame_delay = (self.mock_delay / total_keys) if (self.mock_delay > 0 and total_keys > 0) else 0.0

        def _on_progress(direction: str, done: int, total: int) -> None:
            with self.job_lock:
                self._job["current_direction"] = direction
                self._job["completed_frames"] = done
                self._job["total_frames"] = total
                self._job["progress"] = (done / total) if total > 0 else 1.0

        try:
            with self.infer_lock:
                result = run_clip_pipeline(
                    self.predictor,
                    self.clips,
                    detect_stride=stride,
                    timing=timing,
                    score_thresh=None if thresh is None else float(thresh),
                    warnings=self.warnings,
                    on_progress=_on_progress,
                    frame_delay=frame_delay,
                )
            elapsed = time.perf_counter() - start_time
            with self.job_lock:
                self._job["status"] = "done"
                self._job["progress"] = 1.0
                self._job["completed_frames"] = total_keys
                self._job["total_frames"] = total_keys
                self._job["current_direction"] = None
                self._job["finished_at"] = time.perf_counter()
                self._job["elapsed_sec"] = elapsed
                self._job["error"] = None
                self._job["result"] = result
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - start_time
            with self.job_lock:
                self._job["status"] = "error"
                self._job["finished_at"] = time.perf_counter()
                self._job["elapsed_sec"] = elapsed
                self._job["error"] = str(exc)
                self._job["result"] = None

    def start_background_inference(self, body: dict | None = None, *, force: bool = False) -> dict:
        """Start background inference on loaded clips if not already running or completed."""
        payload = dict(body or {})
        with self.job_lock:
            status = self._job["status"]
            if status == "running":
                return self._job_status_unlocked()
            if status == "done" and not force:
                return self._job_status_unlocked()
            self._job = self._empty_job()
            self._job["status"] = "running"
            self._job["started_at"] = time.perf_counter()
            snapshot = self._job_status_unlocked()

        worker = threading.Thread(
            target=self._run_inference_job,
            args=(payload,),
            name="gui-bg-inference",
            daemon=True,
        )
        worker.start()
        return snapshot

    def _job_status_unlocked(self) -> dict:
        j = self._job
        elapsed = j["elapsed_sec"]
        if j["status"] == "running" and j["started_at"] is not None:
            elapsed = time.perf_counter() - j["started_at"]
        return {
            "status": j["status"],
            "progress": round(float(j["progress"]), 4),
            "completed_frames": int(j["completed_frames"]),
            "total_frames": int(j["total_frames"]),
            "current_direction": j["current_direction"],
            "elapsed_sec": round(float(elapsed), 2),
            "error": j["error"],
        }

    def process(self, body: dict) -> dict:
        """Synchronous compatibility endpoint for `/api/process`."""
        custom_sources = body.get("sources")
        if custom_sources:
            max_frames = int(body.get("max_frames", self.defaults["max_frames"]))
            fps = body.get("fps")
            clips, warnings = load_all_clips(
                custom_sources,
                max_frames=max_frames,
                fps=None if fps is None else float(fps),
                default_fps=float(self.defaults["fps"]),
            )
            self.clips = clips
            self.warnings = warnings
        stride = int(body.get("stride", self.defaults["stride"]))
        thresh = body.get("score_thresh", self.defaults["score_thresh"])
        timing = timing_from_dict(body.get("timing"))
        with self.infer_lock:
            result = run_clip_pipeline(
                self.predictor,
                self.clips,
                detect_stride=stride,
                timing=timing,
                score_thresh=None if thresh is None else float(thresh),
                warnings=self.warnings,
            )
        with self.job_lock:
            self._job["status"] = "done"
            self._job["progress"] = 1.0
            self._job["result"] = result
            self._job["error"] = None
        return result


def make_handler(state: DemoState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # keep console quiet
            pass

        def _send(
            self,
            code: int,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/api/info":
                return self._json(
                    200,
                    {
                        **state.info,
                        "session_id": state.session_id,
                        "defaults": state.defaults,
                        "clips": state.clips_meta(),
                        "warnings": state.warnings,
                        "inference": state.job_status(),
                    },
                )
            if url.path == "/api/inference/status":
                return self._json(200, state.job_status())
            if url.path == "/api/inference/result":
                status = state.job_status()
                if status["status"] == "error":
                    return self._json(400, {"error": status["error"] or "Inference failed"})
                result = state.job_result()
                if result is None:
                    return self._json(202, status)
                return self._json(200, result)
            if url.path == "/api/frame":
                query = parse_qs(url.query)
                direction = query.get("dir", [""])[0]
                clip = state.clips.get(direction)
                if clip is None:
                    return self._json(404, {"error": "direction not found"})
                try:
                    index = int(query.get("i", [""])[0])
                except ValueError:
                    index = -1
                if not 0 <= index < clip.num_frames:
                    return self._json(404, {"error": "frame not found"})
                return self._send(
                    200,
                    clip.get_jpeg(index),
                    "image/jpeg",
                    cache_control="public, max-age=3600, immutable",
                )
            # Static files: "/" -> index.html, only names directly inside STATIC_DIR
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            file = STATIC_DIR / name
            if "/" in name or not file.is_file() or file.suffix not in _STATIC_TYPES:
                return self._json(404, {"error": "not found"})
            self._send(200, file.read_bytes(), _STATIC_TYPES[file.suffix] + "; charset=utf-8")

        def do_POST(self) -> None:
            url = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw or b"{}")
            except (ValueError, TypeError) as exc:
                return self._json(400, {"error": str(exc)})

            if url.path == "/api/inference/start":
                force = bool(body.get("force", False))
                return self._json(200, state.start_background_inference(body, force=force))
            if url.path == "/api/process":
                try:
                    return self._json(200, state.process(body))
                except (ValueError, TypeError, FileNotFoundError, RuntimeError) as exc:
                    return self._json(400, {"error": str(exc)})
            return self._json(404, {"error": "not found"})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive traffic light GUI demo")
    parser.add_argument("--config", default=None, help="Experiment YAML or resolved_config.json")
    parser.add_argument(
        "--mock",
        nargs="?",
        const="data/mock",
        default=None,
        help="Use mock frames + mock detector from this folder (generated if missing)",
    )
    parser.add_argument(
        "--mock-delay",
        type=float,
        default=0.0,
        help="Optional artificial total inference delay in seconds (for previewing loading state)",
    )
    parser.add_argument("--weights", default=None, help="Trained weights/checkpoint (.pth)")
    parser.add_argument("--device", default=None, help="cpu, cuda, mps or auto")
    parser.add_argument("--score-thresh", type=float, default=0.4, help="Confidence threshold")
    # Detection stride (1 = detect every frame; >1 interpolates boxes so playback stays full-FPS)
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Run detector every N-th frame (intermediate frames interpolate boxes for smooth video)",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Frames kept per approach")
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Playback frame rate (auto-detected for videos; default 25 for real folders, 10 for mock)",
    )
    for d in DIRECTIONS:
        parser.add_argument(f"--{d}", default="", help=f"Default frame folder/video for {d}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sources = {d: getattr(args, d) for d in DIRECTIONS}
    if args.mock is not None:
        mock_dir = Path(args.mock)
        if not all((mock_dir / d).is_dir() for d in DIRECTIONS):
            print(f"Generating mock frames in {mock_dir} ...")
            generate_mock_data(mock_dir)
        predictor = MockPredictor()
        # Empty direction arguments fall back to the mock folders
        sources = {d: sources[d] or str(mock_dir / d) for d in DIRECTIONS}
        mode_defaults = (1, 150, 10.0)
        info = {
            "architecture": "mock",
            "variant": "replay annotations",
            "class_names": predictor.class_names,
            "weights": f"mock data {mock_dir}",
            "device": predictor.device,
        }
    else:
        if args.config is None:
            parser.error("--config is required unless --mock is used")
        overrides = [f"device={args.device}"] if args.device else []
        config = load_experiment_config(args.config, overrides=overrides)
        predictor = DetectorPredictor.from_config(config, weights_path=args.weights)
        if args.weights is None:
            print("WARNING: no --weights given; detector runs with untrained weights.")
        mode_defaults = (1, 150, 25.0)
        info = {
            "architecture": config.model.architecture,
            "variant": config.model.variant,
            "class_names": list(config.model.class_names),
            "weights": args.weights,
            "device": str(predictor.device),
        }
    stride = args.stride if args.stride is not None else mode_defaults[0]
    max_frames = args.max_frames if args.max_frames is not None else mode_defaults[1]
    default_fps = args.fps if args.fps is not None else mode_defaults[2]
    defaults = {
        "stride": stride,
        "max_frames": max_frames,
        "fps": default_fps,
        "fps_override": args.fps,
        "score_thresh": args.score_thresh,
        "sources": sources,
        "timing": asdict(SignalTiming()),
    }
    state = DemoState(predictor, info, defaults, mock_delay=args.mock_delay)
    if state.warnings:
        for d, msg in state.warnings.items():
            print(f"WARNING [{d}]: {msg}")
    # The page fetches many frames; the default backlog (5) resets connections
    ThreadingHTTPServer.request_queue_size = 256
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Traffic GUI on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
