"""Verify the versioned Faster R-CNN notebook and its dataset presets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import load_experiment_config

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "original"
    / "train_faster_rcnn_kaggle_v2.ipynb"
)


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_v2_notebook_cells_are_valid_and_unexecuted(notebook: dict) -> None:
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert len({cell["id"] for cell in cells}) == len(cells)
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        if cell["metadata"]["vd_role"] == "source":
            header, source = source.split("\n", 1)
            assert header == f"%%vd_module {cell['metadata']['vd_module']}"
        compile(source, cell["id"], "exec")


@pytest.mark.parametrize(
    ("dataset", "stride_override", "expected_strides", "schedule"),
    [
        ("ua_detrac", None, (5, 10, 10), (36000, 3000, 1000)),
        ("soict", None, (1, 1, 1), (24000, 2000, 500)),
        ("ua_detrac", 2, (2, 10, 10), (36000, 3000, 1000)),
    ],
)
def test_v2_preflight_uses_dataset_strides_and_imagenet_recipe(
    notebook: dict,
    tmp_path: Path,
    dataset: str,
    stride_override: int | None,
    expected_strides: tuple[int, int, int],
    schedule: tuple[int, int, int],
) -> None:
    cells = {
        cell["metadata"]["vd_role"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["metadata"]["vd_role"] in {"settings", "configs", "preflight"}
    }
    ns = {"Path": Path, "json": json}
    exec(cells["settings"], ns)
    exec(cells["configs"], ns)
    # Load the preflight helpers without Kaggle imports or filesystem discovery.
    preflight = cells["preflight"]
    exec(preflight[preflight.index("MODEL_ARCH = ") : preflight.index("\nDATASET_NAME = ")], ns)

    experiment = f"faster_rcnn_r50_fpn_imagenet_{dataset}"
    config_path = tmp_path / f"{experiment}.yaml"
    config_path.write_text(
        ns["EMBEDDED_CONFIGS"][f"configs/experiments/{config_path.name}"], encoding="utf-8"
    )
    settings = ns["SETTINGS"]
    settings["dataset"] = dataset
    assert settings["train_stride"] is None
    if stride_override is not None:
        settings["train_stride"] = stride_override
    base_config = load_experiment_config(config_path)
    overrides = ns["build_overrides"](settings, base_config, dataset, tmp_path, None)
    config = load_experiment_config(config_path, overrides=overrides)

    assert config.data.dataset == dataset
    assert (config.data.train_stride, config.data.val_stride, config.data.test_stride) == expected_strides
    assert config.model.pretrained_backbone is True
    assert config.model.variant == "resnet50_fpn_local"
    assert (
        config.training.max_iterations,
        config.training.validation_interval,
        config.training.scheduler.warmup_iters,
    ) == schedule
    assert config.output_dir == f"/kaggle/working/outputs/{experiment}_v2"
    assert config.run_name == f"{experiment}_v2_kaggle"
