"""End-to-end test of the GUI pipeline with the dummy detector and synthetic frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.config import load_experiment_config
from src.gui.pipeline import average_counts, iter_frames, run_pipeline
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
