"""End-to-end test of the GUI pipeline with the dummy detector and synthetic frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.config import load_experiment_config
from src.gui.pipeline import (
    average_counts,
    compute_running_averages,
    interpolate_detections,
    iter_frames,
    load_all_clips,
    run_clip_pipeline,
    run_pipeline,
)
from src.gui.server import DemoState, make_handler
from src.inference.predictor import DetectorPredictor
from src.traffic import SignalTiming

SMOKE_YAML = Path(__file__).resolve().parent.parent / "configs" / "experiments" / "smoke_dummy.yaml"


def _frames(folder: Path, n: int) -> Path:
    folder.mkdir()
    for i in range(n):
        Image.new("RGB", (64, 48), (i * 10, 0, 0)).save(folder / f"img{i:05d}.jpg")
    return folder


def test_iter_frames_applies_stride_and_limit(tmp_path: Path) -> None:
    folder = _frames(tmp_path / "f", 10)
    assert len(list(iter_frames(folder, stride=3, max_frames=10))) == 4  # 0,3,6,9
    assert len(list(iter_frames(folder, stride=1, max_frames=2))) == 2
    with pytest.raises(FileNotFoundError):
        list(iter_frames(tmp_path / "missing", 1, 1))


def test_average_counts_per_approach() -> None:
    averages = average_counts({"north": [1, 2, 3], "east": [5]})
    assert averages == {"north": 2.0, "south": 0.0, "east": 5.0, "west": 0.0}


def test_run_pipeline_with_dummy_detector(tmp_path: Path) -> None:
    config = load_experiment_config(SMOKE_YAML, overrides=["device=cpu"])
    predictor = DetectorPredictor.from_config(config)
    result = run_pipeline(
        predictor,
        {"north": str(_frames(tmp_path / "n", 6)), "east": str(_frames(tmp_path / "e", 3))},
        stride=1,
        max_frames=10,
        fps=25.0,
        timing=SignalTiming(),
        score_thresh=0.0,
    )
    north = result["directions"]["north"]
    assert len(north["frames"]) == 6 and (north["width"], north["height"]) == (64, 48)
    assert north["counts"] == [len(rows) for rows in north["detections"]]
    assert "south" not in result["directions"]
    assert result["dt"] == pytest.approx(0.04)
    assert result["averages"]["north"] == pytest.approx(sum(north["counts"]) / 6, abs=0.01)
    assert result["averages"]["south"] == 0.0
    ns, ew = result["plan"]["phases"]
    assert ns["demand"] == result["averages"]["north"]


def test_missing_source_is_skipped_with_warning(tmp_path: Path) -> None:
    config = load_experiment_config(SMOKE_YAML, overrides=["device=cpu"])
    predictor = DetectorPredictor.from_config(config)
    kwargs = dict(stride=1, max_frames=5, fps=25.0, timing=SignalTiming())
    sources = {"north": str(_frames(tmp_path / "n", 3)), "south": str(tmp_path / "missing")}
    result = run_pipeline(predictor, sources, **kwargs)
    assert set(result["directions"]) == {"north"}
    assert "south" in result["warnings"]
    # Nothing usable at all is still an error
    with pytest.raises(ValueError):
        run_pipeline(predictor, {"south": str(tmp_path / "missing")}, **kwargs)


def test_mock_data_replays_annotations_through_pipeline(tmp_path: Path) -> None:
    from src.gui.mock import MockPredictor, generate_mock_data

    root = generate_mock_data(tmp_path / "mock", num_frames=20, fps=10.0)
    sources = {d: str(root / d) for d in ("north", "south", "east", "west")}
    result = run_pipeline(
        MockPredictor(), sources, stride=1, max_frames=20, fps=10.0, timing=SignalTiming()
    )
    assert not result["warnings"]
    for d, info in result["directions"].items():
        expected = json.loads((root / d / "annotations.json").read_text())
        assert info["counts"] == [len(expected[k]) for k in sorted(expected)]
    assert len(result["plan"]["phases"]) == 2


def test_interpolate_detections_smooths_boxes_between_keyframes() -> None:
    keyframes = {
        0: [[10.0, 20.0, 50.0, 60.0, 0, 0.8]],
        4: [[30.0, 20.0, 70.0, 60.0, 0, 1.0]],
    }
    full = interpolate_detections(keyframes, num_frames=5)
    assert len(full) == 5
    # Midpoint frame 2 should be linearly interpolated halfway between frame 0 and frame 4
    assert full[2] == [[20.0, 20.0, 60.0, 60.0, 0, 0.9]]
    # Frame 1 (alpha=0.25) moves 25% of the way
    assert full[1] == [[15.0, 20.0, 55.0, 60.0, 0, 0.85]]


def test_compute_running_averages_matches_final_keyframe_mean() -> None:
    run_avg = compute_running_averages([0, 2, 4], [2, 4, 6], num_frames=5)
    assert run_avg == [2.0, 2.0, 3.0, 3.0, 4.0]


def test_run_clip_pipeline_preserves_full_fps_with_stride(tmp_path: Path) -> None:
    from src.gui.mock import MockPredictor, generate_mock_data

    root = generate_mock_data(tmp_path / "mock", num_frames=12, fps=10.0)
    sources = {d: str(root / d) for d in ("north", "south", "east", "west")}
    clips, warnings = load_all_clips(sources, max_frames=12, default_fps=10.0)
    assert not warnings
    assert all(clips[d].num_frames == 12 for d in sources)

    progress_events: list[tuple[str, int, int]] = []
    result = run_clip_pipeline(
        MockPredictor(),
        clips,
        detect_stride=3,
        timing=SignalTiming(),
        warnings=warnings,
        on_progress=lambda d, done, total: progress_events.append((d, done, total)),
    )
    assert progress_events
    assert progress_events[-1][1] == progress_events[-1][2]
    for d in sources:
        info = result["directions"][d]
        # Full 12 frames preserved for smooth playback even with detect_stride=3
        assert info["num_frames"] == 12
        assert len(info["detections"]) == 12
        assert len(info["running_averages"]) == 12
        assert info["running_averages"][-1] == pytest.approx(result["averages"][d], abs=0.01)


def test_server_serves_raw_frames_immediately_and_runs_background_inference(tmp_path: Path) -> None:
    import threading
    import time
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen

    from src.gui.mock import MockPredictor, generate_mock_data

    root = generate_mock_data(tmp_path / "mock", num_frames=10, fps=10.0)
    sources = {d: str(root / d) for d in ("north", "south", "east", "west")}
    defaults = {
        "stride": 1,
        "max_frames": 10,
        "fps": 10.0,
        "fps_override": None,
        "score_thresh": 0.4,
        "sources": sources,
        "timing": {"min_green": 10.0, "max_green": 60.0, "sec_per_vehicle": 2.0, "yellow": 3.0, "all_red": 1.0},
    }
    info = {
        "architecture": "mock",
        "variant": "replay",
        "class_names": list(MockPredictor().class_names),
        "weights": "mock",
        "device": "mock",
    }
    state = DemoState(MockPredictor(), info, defaults)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1) Static HTML/CSS/JS served cleanly
        for path in ("/", "/style.css", "/app.js"):
            with urlopen(base + path) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        # 2) /api/info and /api/frame work immediately BEFORE inference starts
        with urlopen(base + "/api/info") as resp:
            meta = json.loads(resp.read())
            assert meta["clips"]["north"]["num_frames"] == 10
            assert meta["inference"]["status"] == "idle"
        with urlopen(base + "/api/frame?dir=north&i=0") as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"] == "image/jpeg"
            assert resp.read().startswith(b"\xff\xd8")

        # 3) Start background inference & poll until done
        req = Request(base + "/api/inference/start", data=b"{}", method="POST")
        with urlopen(req) as resp:
            started = json.loads(resp.read())
            assert started["status"] in ("running", "done")

        deadline = time.monotonic() + 10.0
        status = started
        while status["status"] != "done" and time.monotonic() < deadline:
            time.sleep(0.05)
            with urlopen(base + "/api/inference/status") as resp:
                status = json.loads(resp.read())
        assert status["status"] == "done"
        assert status["progress"] == 1.0

        # 4) Fetch completed detection + plan payload
        with urlopen(base + "/api/inference/result") as resp:
            result = json.loads(resp.read())
            assert set(result["directions"]) == set(sources)
            assert len(result["directions"]["north"]["detections"]) == 10
            assert len(result["plan"]["phases"]) == 2
    finally:
        server.shutdown()
        server.server_close()
