"""Local web GUI for the adaptive traffic light demo (stdlib HTTP server).

Usage:
    python -m src.gui.server --mock            # synthetic data, no dataset/weights needed
    python -m src.gui.server --config configs/experiments/yolo26m.yaml \
        --weights checkpoints/yolo26m-ua-detrac-musgd.pth --north <frame folder> ...
then open http://127.0.0.1:8000

The server reads local paths typed into the page, so it binds to localhost by default.
"""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from src.config import load_experiment_config
from src.gui.mock import MockPredictor, generate_mock_data
from src.gui.pipeline import run_pipeline
from src.inference.predictor import DetectorPredictor
from src.traffic import DIRECTIONS, SignalTiming, timing_from_dict

STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


class DemoState:
    """Holds the loaded model and the frames of the last processed run."""

    def __init__(
        self, predictor: DetectorPredictor | MockPredictor, info: dict, defaults: dict
    ) -> None:
        self.predictor = predictor
        self.info = info
        self.defaults = defaults
        self.frames: dict[str, list[bytes]] = {}
        self.lock = threading.Lock()  # one Process at a time (shared model)

    def process(self, body: dict) -> dict:
        stride = int(body.get("stride", self.defaults["stride"]))
        max_frames = int(body.get("max_frames", self.defaults["max_frames"]))
        fps = float(body.get("fps", self.defaults["fps"]))
        thresh = body.get("score_thresh", self.defaults["score_thresh"])
        timing = timing_from_dict(body.get("timing"))
        with self.lock:
            result = run_pipeline(
                self.predictor,
                body.get("sources") or self.defaults["sources"],
                stride=stride,
                max_frames=max_frames,
                fps=fps,
                timing=timing,
                score_thresh=None if thresh is None else float(thresh),
            )
            # Keep JPEGs server-side; the page fetches them by index
            self.frames = {d: r.pop("frames") for d, r in result["directions"].items()}
        for d, r in result["directions"].items():
            r["num_frames"] = len(self.frames[d])
        return result


def make_handler(state: DemoState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # keep console quiet
            pass

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/api/info":
                return self._json(200, {**state.info, "defaults": state.defaults})
            if url.path == "/api/frame":
                query = parse_qs(url.query)
                frames = state.frames.get(query.get("dir", [""])[0], [])
                try:
                    index = int(query.get("i", [""])[0])
                except ValueError:
                    index = -1
                if not 0 <= index < len(frames):
                    return self._json(404, {"error": "frame not found"})
                return self._send(200, frames[index], "image/jpeg")
            # Static files: "/" -> index.html, only names directly inside STATIC_DIR
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            file = STATIC_DIR / name
            if "/" in name or not file.is_file() or file.suffix not in _STATIC_TYPES:
                return self._json(404, {"error": "not found"})
            self._send(200, file.read_bytes(), _STATIC_TYPES[file.suffix] + "; charset=utf-8")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/process":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                return self._json(200, state.process(body))
            except (ValueError, TypeError, FileNotFoundError, RuntimeError) as exc:
                return self._json(400, {"error": str(exc)})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive traffic light GUI demo")
    parser.add_argument("--config", default=None, help="Experiment YAML of the detector")
    parser.add_argument(
        "--mock",
        nargs="?",
        const="data/mock",
        default=None,
        help="Use mock frames + mock detector from this folder (generated if missing)",
    )
    parser.add_argument("--weights", default=None, help="Trained weights/checkpoint (.pth)")
    parser.add_argument("--device", default=None, help="cpu, cuda, mps or auto")
    parser.add_argument("--score-thresh", type=float, default=0.4, help="Confidence threshold")
    # None = mode default: real data 5/150/25 (UA-DETRAC), mock 1/600/10
    parser.add_argument("--stride", type=int, default=None, help="Use every N-th source frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Frames kept per approach")
    parser.add_argument("--fps", type=float, default=None, help="Source frame rate")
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
        mode_defaults = (1, 600, 10.0)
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
        mode_defaults = (5, 150, 25.0)
        info = {
            "architecture": config.model.architecture,
            "variant": config.model.variant,
            "class_names": list(config.model.class_names),
            "weights": args.weights,
            "device": str(predictor.device),
        }
    stride, max_frames, fps = (
        given if given is not None else fallback
        for given, fallback in zip((args.stride, args.max_frames, args.fps), mode_defaults)
    )
    defaults = {
        "stride": stride,
        "max_frames": max_frames,
        "fps": fps,
        "score_thresh": args.score_thresh,
        "sources": sources,
        "timing": asdict(SignalTiming()),
    }
    # The page fetches many frames; the default backlog (5) resets connections
    ThreadingHTTPServer.request_queue_size = 256
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(DemoState(predictor, info, defaults))
    )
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
