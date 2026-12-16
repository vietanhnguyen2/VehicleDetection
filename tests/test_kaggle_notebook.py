"""Verification for the standalone Kaggle FCOS, RetinaNet, DETR and Faster R-CNN training notebooks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_fcos_kaggle_notebook import CONFIG_ASSETS, SETTINGS, build_notebook
from scripts.build_kaggle_notebook import NOTEBOOK_SPECS, build_default_settings
from scripts.build_kaggle_notebook import build_notebook as build_model_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "train_fcos_kaggle.ipynb"
NOTEBOOK_PATHS = {
    model: ROOT / "notebooks" / spec.notebook_name for model, spec in NOTEBOOK_SPECS.items()
}


def _cell_text(cell: dict) -> str:
    return "".join(cell["source"])


def test_builder_is_deterministic_valid_and_matches_checked_in_notebook() -> None:
    first = build_notebook(ROOT)
    second = build_notebook(ROOT)
    assert first == second
    assert first["nbformat"] == 4
    assert first["nbformat_minor"] == 5

    ids = [cell["id"] for cell in first["cells"]]
    assert len(ids) == len(set(ids))

    for cell in first["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            src = _cell_text(cell)
            if cell["metadata"].get("vd_role") == "source":
                header, body = src.split("\n", 1)
                assert header.startswith("%%vd_module ")
                compile(body, header, "exec")
            else:
                compile(src, cell["id"], "exec")

    assert NOTEBOOK_PATH.is_file()
    assert json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8")) == first


def test_embedded_modules_and_configs_match_canonical_files_verbatim() -> None:
    notebook = build_notebook(ROOT)
    manifest = notebook["metadata"]["vd_source_manifest"]
    expected_modules = {
        "src",
        "src.config.experiment",
        "src.data.soict.dataset",
        "src.data.soict.dataloader",
        "src.data.ua_detrac.dataset",
        "src.data.ua_detrac.dataloader",
        "src.models.fcos.fcos",
        "src.detectors.local.fcos",
        "src.ops.boxes",
        "src.ops.points",
        "src.training.fcos.target_assignment",
        "src.training.fcos.loss",
        "src.training.trainer",
        "src.inference.fcos.postprocess",
        "src.inference.predictor",
        "src.evaluation.metrics",
        "src.cli.train",
        "src.cli.evaluate",
    }
    assert expected_modules.issubset(manifest)
    assert "src.gui.static" not in manifest

    source_cells = {
        cell["metadata"]["vd_module"]: _cell_text(cell)
        for cell in notebook["cells"]
        if cell["metadata"].get("vd_role") == "source"
    }
    for name, item in manifest.items():
        if item["path"] is None:
            assert name not in source_cells
            continue
        disk_source = (ROOT / item["path"]).read_text(encoding="utf-8")
        assert item["sha256"] == hashlib.sha256(disk_source.encode("utf-8")).hexdigest()
        assert source_cells[name] == f"%%vd_module {name}\n" + disk_source

    config_hashes = notebook["metadata"]["vd_config_sha256"]
    for rel_path in CONFIG_ASSETS:
        disk_text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert config_hashes[rel_path] == hashlib.sha256(disk_text.encode("utf-8")).hexdigest()


def test_default_settings_use_kaggle_dataset_path_and_safe_defaults() -> None:
    assert SETTINGS["dataset"] == "ua_detrac"
    assert SETTINGS["data_root"] == "/kaggle/input/datasets/bratjay/ua-detrac-orig"
    assert SETTINGS["soict_data_root"] == "/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco"
    assert SETTINGS["output_dir"] == "/kaggle/working/outputs/exp02_fcos_r50_fpn"
    assert SETTINGS["num_workers"] == 0
    assert SETTINGS["max_iterations"] == 15000
    assert SETTINGS["validation_interval"] == 1500
    assert SETTINGS["checkpoint_interval"] == 1500
    assert SETTINGS["test_stride"] == 10
    assert SETTINGS["pretrained_backbone"] is True
    assert SETTINGS["trainable_backbone_layers"] == 3
    assert SETTINGS["freeze_backbone_bn"] is True
    assert SETTINGS["augment_enabled"] is True
    assert SETTINGS["horizontal_flip_prob"] == 0.5
    assert SETTINGS["smoke_test"] is False
    assert SETTINGS["run_test_eval"] is True
    assert SETTINGS["resume"] is None


def test_retinanet_notebook_is_checked_in_and_differs_from_fcos_only_by_model() -> None:
    retina = build_model_notebook(ROOT, model="retinanet")
    assert retina == build_model_notebook(ROOT, model="retinanet")
    assert json.loads(NOTEBOOK_PATHS["retinanet"].read_text(encoding="utf-8")) == retina
    assert {
        "src.detectors.local.retinanet",
        "src.models.retinanet.retinanet",
        "src.ops.anchors",
        "src.training.retinanet.anchor_matching",
        "src.inference.retinanet.postprocess",
    }.issubset(retina["metadata"]["vd_source_manifest"])
    assert set(retina["metadata"]["vd_config_sha256"]) == set(NOTEBOOK_SPECS["retinanet"].config_assets)

    fcos = build_notebook(ROOT)
    fcos_cells = {c["id"]: _cell_text(c) for c in fcos["cells"]}
    for cell in retina["cells"]:
        role = cell["metadata"]["vd_role"]
        if role in {"source", "module_setup", "configs", "settings"}:
            continue
        expected = (
            fcos_cells[cell["id"]]
            .replace("fcos_r50_fpn", "retinanet_r50_fpn")
            .replace("FCOS", "RetinaNet")
        )
        assert _cell_text(cell) == expected, role

    settings = build_default_settings(NOTEBOOK_SPECS["retinanet"])
    assert settings["output_dir"] == "/kaggle/working/outputs/exp05_retinanet_r50_fpn"
    assert settings["run_name"] == "retinanet_r50_fpn_kaggle"
    assert {k: v for k, v in settings.items() if k not in {"output_dir", "run_name"}} == {
        k: v for k, v in SETTINGS.items() if k not in {"output_dir", "run_name"}
    }


def test_detr_notebook_is_checked_in_with_detr_modules_configs_and_recipe() -> None:
    detr = build_model_notebook(ROOT, model="detr")
    assert detr == build_model_notebook(ROOT, model="detr")
    assert json.loads(NOTEBOOK_PATHS["detr"].read_text(encoding="utf-8")) == detr
    assert {
        "src.detectors.local.detr",
        "src.detectors.local.detr_common",
        "src.models.detr.detr",
        "src.training.detr.matcher",
        "src.training.detr.loss",
        "src.inference.detr.postprocess",
    }.issubset(detr["metadata"]["vd_source_manifest"])
    assert set(detr["metadata"]["vd_config_sha256"]) == set(NOTEBOOK_SPECS["detr"].config_assets)

    settings = build_default_settings(NOTEBOOK_SPECS["detr"])
    assert settings["output_dir"] == "/kaggle/working/outputs/exp03_detr_r50"
    assert settings["run_name"] == "detr_r50_kaggle"
    model_specific = {"output_dir", "run_name", "max_iterations", "validation_interval",
                      "checkpoint_interval", "lr"}
    assert {k: settings[k] for k in model_specific - {"output_dir", "run_name"}} == {
        "max_iterations": 20000, "validation_interval": 2000, "checkpoint_interval": 2000,
        "lr": 0.0001,
    }
    assert {k: v for k, v in settings.items() if k not in model_specific} == {
        k: v for k, v in SETTINGS.items() if k not in model_specific
    }
    intro = next(_cell_text(c) for c in detr["cells"] if "From Scratch" in _cell_text(c))
    assert "DETR From Scratch" in intro and "`20,000` iterations (≈ 11.9 epochs" in intro


def test_faster_rcnn_notebook_is_checked_in_with_its_modules_configs_and_schedule() -> None:
    notebook = build_model_notebook(ROOT, model="faster_rcnn")
    assert json.loads(NOTEBOOK_PATHS["faster_rcnn"].read_text(encoding="utf-8")) == notebook
    assert {
        "src.detectors.local.faster_rcnn",
        "src.models.faster_rcnn.faster_rcnn",
        "src.training.faster_rcnn.box_sampling",
        "src.training.faster_rcnn.loss",
        "src.inference.faster_rcnn.proposals",
        "src.inference.faster_rcnn.postprocess",
    }.issubset(notebook["metadata"]["vd_source_manifest"])
    assert set(notebook["metadata"]["vd_config_sha256"]) == set(
        NOTEBOOK_SPECS["faster_rcnn"].config_assets
    )
    settings = build_default_settings(NOTEBOOK_SPECS["faster_rcnn"])
    assert settings["run_name"] == "faster_rcnn_r50_fpn_kaggle"
    assert (settings["max_iterations"], settings["validation_interval"], settings["warmup_iters"],
            settings["train_stride"], settings["lr"]) == (36000, 3000, 1000, 5, 0.005)


@pytest.mark.parametrize("model", ["fcos", "retinanet", "detr", "faster_rcnn"])
def test_isolated_execution_without_checkout_trains_evaluates_and_infers(
    tmp_path: Path, model: str
) -> None:
    """Execute the standalone notebook in an isolated process with NO repo checkout."""
    script = f"""
import json
import sys
import types
from pathlib import Path

import matplotlib
import torch
from PIL import Image

matplotlib.use("Agg")
torch.set_num_threads(1)

# This subprocess has no IPython shell, even if the package is installed.
try:
    import IPython.core.magic as magic_mod
except ImportError:
    ip_mod = types.ModuleType("IPython")
    ip_mod.version_info = (8, 30)
    ip_mod.get_ipython = lambda: None
    core_mod = types.ModuleType("IPython.core")
    magic_mod = types.ModuleType("IPython.core.magic")
    display_mod = types.ModuleType("IPython.display")
    display_mod.Image = lambda filename=None: f"<Image:{{filename}}>"
    display_mod.display = lambda obj: None
    sys.modules["IPython"] = ip_mod
    sys.modules["IPython.core"] = core_mod
    sys.modules["IPython.core.magic"] = magic_mod
    sys.modules["IPython.display"] = display_mod
magic_mod.register_cell_magic = lambda fn: fn

nb = json.loads(Path({str(NOTEBOOK_PATHS[model])!r}).read_text(encoding="utf-8"))
ns = {{}}


def run_role_cells(roles):
    for cell in nb["cells"]:
        role = cell["metadata"].get("vd_role")
        if role not in roles:
            continue
        src = "".join(cell["source"])
        if role == "source":
            header, body = src.split("\\n", 1)
            magic_name, line = header[2:].split(" ", 1)
            ns[magic_name](line, body)
        else:
            exec(compile(src, f"cell:{{cell['id']}}", "exec"), ns)


# 1. Load embedded modules and configs without any repo checkout on sys.path.
run_role_cells(("module_setup", "source", "configs", "loader", "settings"))

import src.config.experiment as exp_mod
import src.detectors.local.{model} as fcos_mod

assert getattr(exp_mod, "__embedded_vd__", False) is True
assert exp_mod.__file__.startswith("/__vd_embedded__/")
assert getattr(fcos_mod, "__embedded_vd__", False) is True

# Verify broken module edit fails cleanly without corrupting EMBEDDED_SOURCES.
saved_src = ns["EMBEDDED_SOURCES"]["src.config.model"]["source"]
try:
    ns["vd_module"]("src.config.model", "def broken(")
except SyntaxError:
    pass
else:
    raise AssertionError("Broken Python was accepted by %%vd_module")
assert ns["EMBEDDED_SOURCES"]["src.config.model"]["source"] == saved_src

# 2. Build a tiny UA-DETRAC-structured mini-dataset in tmp_path.
work = Path({str(tmp_path)!r})
ds_root = work / "ua-detrac-orig"
img_root = ds_root / "DETRAC-Images" / "DETRAC-Images"
train_xml = ds_root / "DETRAC-Train-Annotations-XML" / "DETRAC-Train-Annotations-XML"
test_xml = ds_root / "DETRAC-Test-Annotations-XML" / "DETRAC-Test-Annotations-XML"
train_xml.mkdir(parents=True, exist_ok=True)
test_xml.mkdir(parents=True, exist_ok=True)

def make_xml(video):
    return (
        f'<sequence name="{{video}}">\\n'
        f'  <sequence_attribute camera_state="stable" sence_weather="sunny"/>\\n'
        f'  <ignored_region><box left="70.0" top="0.0" width="20.0" height="15.0"/></ignored_region>\\n'
        f'  <frame density="1" num="1"><target_list><target id="1">'
        f'<box left="10.0" top="10.0" width="32.0" height="24.0"/>'
        f'<attribute orientation="0.0" speed="1.0" trajectory_length="1" truncation_ratio="0.0" vehicle_type="car"/>'
        f'</target></target_list></frame>\\n'
        f'  <frame density="1" num="2"><target_list><target id="1">'
        f'<box left="12.0" top="10.0" width="32.0" height="24.0"/>'
        f'<attribute orientation="0.0" speed="1.0" trajectory_length="2" truncation_ratio="0.0" vehicle_type="car"/>'
        f'</target></target_list></frame>\\n'
        f'</sequence>\\n'
    )

for video, xml_dir in (("MVI_00001", train_xml), ("MVI_00002", train_xml), ("MVI_00003", test_xml)):
    vdir = img_root / video
    vdir.mkdir(parents=True, exist_ok=True)
    for frame in (1, 2):
        Image.new("RGB", (96, 64), (40 * frame, 80, 120)).save(vdir / f"img{{frame:05d}}.jpg")
    (xml_dir / f"{{video}}.xml").write_text(make_xml(video), encoding="utf-8")

mini_split = work / "mini_split.json"
mini_split.write_text(json.dumps({{
    "scene_groups": {{"G01": ["MVI_00001"], "G02": ["MVI_00002"]}},
    "val_groups": ["G02"],
    "classes": ["car", "bus", "van", "others"],
}}), encoding="utf-8")
ns["SPLIT_CONFIG_PATH"] = mini_split

mini_base_cfg = work / "mini_fcos.yaml"
mini_base_cfg.write_text(
    ns["BASE_CONFIG_PATH"]
    .read_text(encoding="utf-8")
    .replace("min_size: 540", "min_size: 64")
    .replace("max_size: 960", "max_size: 96"),
    encoding="utf-8",
)
ns["BASE_CONFIG_PATH"] = mini_base_cfg

# Configure fast 2-iteration CPU run exercising in-training eval + final best/last/test eval + infer.
ns["SETTINGS"].update({{
    "data_root": str(ds_root),
    "output_dir": str(work / "outputs" / "{model}_isolated"),
    "device": "cpu",
    "amp_enabled": False,
    "pretrained_backbone": False,
    "max_iterations": 2,
    "validation_interval": 1,
    "checkpoint_interval": 1,
    "log_interval": 1,
    "timing_iters": 1,
    "warmup_iters": 1,
    "early_stopping_patience": 0,
    "train_stride": 1,
    "val_stride": 1,
    "test_stride": 1,
    "train_batch_size": 1,
    "eval_batch_size": 1,
    "num_workers": 0,
    "run_test_eval": True,
}})

run_role_cells(("preflight", "train", "curves", "eval", "infer", "artifacts"))

out_dir = ns["OUTPUT_DIR"]
for expected in (
    "source_manifest.json",
    "train_data_preview.png",
    "resolved_config.json",
    "run_summary.json",
    "training_history.jsonl",
    "training_curves.png",
    "validation_metrics.json",
    "checkpoints/best_weights.pth",
    "checkpoints/final_weights.pth",
    "checkpoints/last_checkpoint.pth",
    "eval_val_best.json",
    "eval_val_best.report.txt",
    "eval_val_last.json",
    "eval_val_last.report.txt",
    "eval_test_best.json",
    "eval_test_best.report.txt",
):
    assert (out_dir / expected).is_file(), f"Missing artifact: {{expected}}"

assert len(list((out_dir / "val_samples").glob("*.png"))) == 2
print("ISOLATED_NOTEBOOK_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part
        for part in env.get("PYTHONPATH", "").split(os.pathsep)
        if part and Path(part).resolve() != ROOT
    )
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-"],
        input=script,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    assert "ISOLATED_NOTEBOOK_OK" in run.stdout
