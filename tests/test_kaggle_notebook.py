"""Verification for the standalone Kaggle FCOS, RetinaNet, DETR, YOLO26m and Faster R-CNN training notebooks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from scripts.build_fcos_kaggle_notebook import CONFIG_ASSETS, SETTINGS, build_notebook
from scripts.build_kaggle_notebook import (
    ALL_NOTEBOOK_SPECS,
    IMPROVED_NOTEBOOK_SPECS,
    NOTEBOOK_SPECS,
    PREFLIGHT_SOURCE,
    build_default_settings,
)
from scripts.build_kaggle_notebook import build_notebook as build_model_notebook
from src.config import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / NOTEBOOK_SPECS["fcos"].notebook_name
NOTEBOOK_PATHS = {
    model: ROOT / "notebooks" / spec.notebook_name for model, spec in ALL_NOTEBOOK_SPECS.items()
}


def _cell_text(cell: dict) -> str:
    return "".join(cell["source"])


@pytest.mark.parametrize("model", list(ALL_NOTEBOOK_SPECS))
def test_builder_is_deterministic_valid_and_matches_checked_in_notebook(model: str) -> None:
    first = build_model_notebook(ROOT, model=model)
    second = build_model_notebook(ROOT, model=model)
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

    nb_path = NOTEBOOK_PATHS[model]
    assert nb_path.is_file()
    assert json.loads(nb_path.read_text(encoding="utf-8")) == first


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
        "src.models.yolo26m.yolo26m",
        "src.detectors.local.yolo26m",
        "src.ops.boxes",
        "src.ops.points",
        "src.training.fcos.target_assignment",
        "src.training.fcos.loss",
        "src.training.yolo26m.loss",
        "src.training.musgd",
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
    assert SETTINGS["soict_data_root"] is None
    assert SETTINGS["output_dir"] is None
    assert SETTINGS["run_name"] is None
    assert SETTINGS["num_workers"] == 0
    assert SETTINGS["max_iterations"] == 15000
    assert SETTINGS["validation_interval"] == 1500
    assert SETTINGS["checkpoint_interval"] == 1500
    assert SETTINGS["train_stride"] is None
    assert SETTINGS["val_stride"] is None
    assert SETTINGS["test_stride"] is None
    assert SETTINGS["pretrained_backbone"] is True
    assert SETTINGS["trainable_backbone_layers"] == 3
    assert SETTINGS["freeze_backbone_bn"] is True
    assert SETTINGS["optimizer"] == "sgd"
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
            .replace("exp02_fcos_r50_fpn_soict", "exp05_retinanet_r50_fpn_soict")
            .replace("fcos_r50_fpn", "retinanet_r50_fpn")
            .replace('MODEL_ARCH = "fcos"', 'MODEL_ARCH = "retinanet"')
            .replace("FCOS", "RetinaNet")
        )
        assert _cell_text(cell) == expected, role

    settings = build_default_settings(NOTEBOOK_SPECS["retinanet"])
    assert settings == SETTINGS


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
    model_specific = {
        "optimizer",
        "max_iterations",
        "validation_interval",
        "checkpoint_interval",
        "lr",
    }
    assert {k: settings[k] for k in model_specific} == {
        "optimizer": "adamw",
        "max_iterations": 20000,
        "validation_interval": 2000,
        "checkpoint_interval": 2000,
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
    assert settings["lr"] == 0.005
    for key in ("max_iterations", "validation_interval", "checkpoint_interval", "warmup_iters"):
        assert settings[key] is None


def test_yolo26m_notebook_is_checked_in_and_embeds_yolo_setup() -> None:
    yolo = build_model_notebook(ROOT, model="yolo26m")
    assert json.loads(NOTEBOOK_PATHS["yolo26m"].read_text(encoding="utf-8")) == yolo
    assert {
        "src.detectors.local.yolo26m",
        "src.models.yolo26m.yolo26m",
        "src.models.yolo26m.pretrained_backbone",
        "src.training.yolo26m.loss",
        "src.training.musgd",
    }.issubset(yolo["metadata"]["vd_source_manifest"])
    assert set(yolo["metadata"]["vd_config_sha256"]) == set(NOTEBOOK_SPECS["yolo26m"].config_assets)

    cells_by_role = {
        cell["metadata"]["vd_role"]: _cell_text(cell)
        for cell in yolo["cells"]
        if cell["metadata"]["vd_role"] != "source"
    }
    assert "ensure_yolo26m_ultralytics" in cells_by_role["dependencies"]
    assert "resolve_yolo26m_backbone_weights" in cells_by_role["preflight"]
    assert 'MODEL_ARCH = "yolo26m"' in cells_by_role["preflight"]

    settings = build_default_settings(NOTEBOOK_SPECS["yolo26m"])
    assert settings["optimizer"] == "musgd"
    assert settings["backbone_weights"] is None
    assert settings["max_iterations"] is None
    assert settings["validation_interval"] is None
    assert settings["checkpoint_interval"] is None
    assert settings["early_stopping_patience"] is None
    assert settings["infer_score_thresh"] == pytest.approx(0.25)
    assert "trainable_backbone_layers" not in settings
    assert "freeze_backbone_bn" not in settings


def test_improved_small_object_notebooks_are_checked_in_and_embed_improved_presets() -> None:
    expected_checks = {
        "fcos_p2": ("fcos", "configs/experiments/fcos_r50_fpn_p2_soict.yaml"),
        "retinanet_small_giou": ("retinanet", "configs/experiments/retinanet_r50_fpn_small_giou_soict.yaml"),
        "faster_rcnn_small_nwd": ("faster_rcnn", "configs/experiments/faster_rcnn_r50_fpn_small_nwd_soict.yaml"),
        "yolo26m_small_nwd": ("yolo26m", "configs/experiments/yolo26m_small_nwd_soict.yaml"),
    }
    assert set(IMPROVED_NOTEBOOK_SPECS) == set(expected_checks)
    for key, (arch, soict_cfg) in expected_checks.items():
        spec = IMPROVED_NOTEBOOK_SPECS[key]
        assert spec.notebook_name.startswith("improved/")
        assert spec.soict_config == soict_cfg
        nb_path = NOTEBOOK_PATHS[key]
        assert nb_path.is_file()
        nb = build_model_notebook(ROOT, model=key)
        assert json.loads(nb_path.read_text(encoding="utf-8")) == nb
        assert set(nb["metadata"]["vd_config_sha256"]) == set(spec.config_assets)
        settings = build_default_settings(spec)
        assert settings["dataset"] == "soict"
        assert settings["soict_data_root"] == (
            "/kaggle/input/datasets/phamduccuong05/soict-camera-split/SOICT_HACKATHON_DATA_ver2"
        )
        assert settings["max_iterations"] == 15000
        assert settings["validation_interval"] == 1500
        assert settings["checkpoint_interval"] == 1500
        assert settings["warmup_iters"] == 500
        assert settings["early_stopping_patience"] == 5
        assert settings["output_dir"].endswith("_soict_v2")
        preflight = next(_cell_text(c) for c in nb["cells"] if c["metadata"].get("vd_role") == "preflight")
        assert f'MODEL_ARCH = "{arch}"' in preflight
        if key in {"faster_rcnn_small_nwd", "yolo26m_small_nwd"}:
            assert settings["scale_jitter_prob"] == pytest.approx(0.5)
            assert settings["scale_jitter_range"] == [0.8, 1.25]


def test_soict_preflight_auto_strides_and_multi_dataset_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SOICT auto-resolves 1/1/1 strides, dataset output_dir, and rejects ambiguous mounts."""
    if "IPython" not in sys.modules:
        ip_mod = types.ModuleType("IPython")
        display_mod = types.ModuleType("IPython.display")
        display_mod.Image = lambda filename=None: f"<Image:{filename}>"
        display_mod.display = lambda obj: None
        monkeypatch.setitem(sys.modules, "IPython", ip_mod)
        monkeypatch.setitem(sys.modules, "IPython.display", display_mod)

    # Extract pure helper definitions from PREFLIGHT_SOURCE without executing module-level preflight.
    helpers_code = PREFLIGHT_SOURCE.split('DATASET_NAME = str(SETTINGS.get("dataset"', 1)[0]
    ns: dict = {}
    exec(compile(helpers_code, "preflight_helpers", "exec"), ns)

    def _make_soict_dir(root: Path) -> None:
        for split in ("train", "valid"):
            (root / split).mkdir(parents=True, exist_ok=True)
            (root / split / "_annotations.coco.json").write_text("{}", encoding="utf-8")

    fake_input = tmp_path / "kaggle_input"
    nested_v2 = fake_input / "soict-v2-slug" / "SOICT_HACKATHON_DATA_ver2"
    _make_soict_dir(nested_v2)

    resolved_single = ns["resolve_kaggle_soict_root"](None, search_base=fake_input)
    assert resolved_single == nested_v2.resolve()

    # Adding a shallower v1 dataset alongside the nested v2 dataset must fail loudly.
    shallow_v1 = fake_input / "soict-v1-slug"
    _make_soict_dir(shallow_v1)
    with pytest.raises(RuntimeError, match="Found multiple SOICT COCO datasets"):
        ns["resolve_kaggle_soict_root"](None, search_base=fake_input)

    # Explicit path still resolves cleanly even when multiple datasets exist.
    explicit = ns["resolve_kaggle_soict_root"](fake_input / "soict-v2-slug", search_base=fake_input)
    assert explicit.resolve() == nested_v2.resolve()

    # Verify SOICT overrides auto-resolve 1/1/1 strides and per-model recipes for all 4 models.
    for model_key, exp_id, opt_name, expected_iters, expected_val, expected_ckpt, expected_patience in (
        ("fcos", "exp02_fcos_r50_fpn_soict", "sgd", 15000, 1500, 1500, 5),
        ("retinanet", "exp05_retinanet_r50_fpn_soict", "sgd", 15000, 1500, 1500, 5),
        ("detr", "exp03_detr_r50_soict", "adamw", 20000, 2000, 2000, 5),
        ("yolo26m", "yolo26m_soict_coco_backbone", "musgd", 24000, 2000, 2000, 10),
        ("faster_rcnn", "faster_rcnn_r50_fpn_imagenet_soict", "sgd", 24000, 2000, 2000, 5),
    ):
        spec = NOTEBOOK_SPECS[model_key]
        base_cfg = load_experiment_config(ROOT / spec.soict_config)
        settings = build_default_settings(spec)
        settings["dataset"] = "soict"
        overrides = ns["build_overrides"](settings, base_cfg, "soict", nested_v2, None)
        cfg = load_experiment_config(ROOT / spec.soict_config, overrides=overrides)
        assert cfg.data.dataset == "soict"
        assert (cfg.data.train_stride, cfg.data.val_stride, cfg.data.test_stride) == (1, 1, 1)
        assert cfg.data.mask_ignored_on_train is False
        assert cfg.output_dir == f"/kaggle/working/outputs/{exp_id}"
        assert cfg.training.optimizer.name == opt_name
        assert cfg.training.max_iterations == expected_iters
        assert cfg.training.validation_interval == expected_val
        assert cfg.training.checkpoint.interval == expected_ckpt
        assert cfg.training.early_stopping.patience == expected_patience
        if model_key == "faster_rcnn":
            assert cfg.training.scheduler.warmup_iters == 500

    # Verify UA-DETRAC mode auto-resolves 10/10/10 strides and UA-DETRAC preset schedule.
    yolo_spec = NOTEBOOK_SPECS["yolo26m"]
    yolo_ua_base = load_experiment_config(ROOT / yolo_spec.ua_detrac_config)
    yolo_ua_settings = build_default_settings(yolo_spec)
    ua_overrides = ns["build_overrides"](
        yolo_ua_settings,
        yolo_ua_base,
        "ua_detrac",
        tmp_path / "ua-detrac-orig",
        ROOT / "configs" / "ua_detrac_split.json",
    )
    yolo_ua_cfg = load_experiment_config(ROOT / yolo_spec.ua_detrac_config, overrides=ua_overrides)
    assert (yolo_ua_cfg.data.train_stride, yolo_ua_cfg.data.val_stride, yolo_ua_cfg.data.test_stride) == (10, 10, 10)
    assert yolo_ua_cfg.data.mask_ignored_on_train is True
    assert yolo_ua_cfg.output_dir == "/kaggle/working/outputs/yolo26m_ua_detrac_coco_backbone"
    assert yolo_ua_cfg.training.max_iterations == 15000
    assert yolo_ua_cfg.training.validation_interval == 1500
    assert yolo_ua_cfg.training.checkpoint.interval == 1500
    assert yolo_ua_cfg.training.early_stopping.patience == 5


@pytest.mark.parametrize("model", list(ALL_NOTEBOOK_SPECS))
def test_isolated_execution_without_checkout_trains_evaluates_and_infers(
    tmp_path: Path, model: str
) -> None:
    """Execute the standalone notebook in an isolated process with NO repo checkout."""
    spec = ALL_NOTEBOOK_SPECS[model]
    arch = spec.model
    ua_detrac_cfg_key = spec.ua_detrac_config
    # Offline CPU test avoids optional ultralytics (MuSGD) for YOLO26m while keeping each other model's optimizer.
    optimizer_override = '"optimizer": "sgd",' if arch == "yolo26m" else ""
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
import src.detectors.local.{arch} as det_mod

assert getattr(exp_mod, "__embedded_vd__", False) is True
assert exp_mod.__file__.startswith("/__vd_embedded__/")
assert getattr(det_mod, "__embedded_vd__", False) is True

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

mini_base_cfg = work / "mini_model.yaml"
mini_base_cfg.write_text(
    ns["CONFIG_PATHS"][{ua_detrac_cfg_key!r}]
    .read_text(encoding="utf-8")
    .replace("min_size: 540", "min_size: 64")
    .replace("max_size: 960", "max_size: 96"),
    encoding="utf-8",
)
ns["CONFIG_PATHS"][{ua_detrac_cfg_key!r}] = mini_base_cfg
ns["BASE_CONFIG_PATH"] = mini_base_cfg

# Configure fast 2-iteration CPU run exercising in-training eval + final best/last/test eval + infer.
ns["SETTINGS"].update({{
    "dataset": "ua_detrac",
    "data_root": str(ds_root),
    "output_dir": str(work / "outputs" / "{model}_isolated"),
    "device": "cpu",
    "amp_enabled": False,
    "pretrained_backbone": False,
    {optimizer_override}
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
    "benchmark_warmup_iters": 1,
    "benchmark_measure_images": 2,
}})

run_role_cells(("preflight", "train", "curves", "eval", "benchmark", "infer", "artifacts"))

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
    "efficiency_benchmark.json",
):
    assert (out_dir / expected).is_file(), f"Missing artifact: {{expected}}"

eff = json.loads((out_dir / "efficiency_benchmark.json").read_text(encoding="utf-8"))
assert eff["total_params"] > 0 and eff["weights_size_mb"] > 0
assert eff["latency_mean_ms"] > 0 and eff["fps_mean"] > 0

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
        timeout=180,
    )
    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    assert "ISOLATED_NOTEBOOK_OK" in run.stdout
