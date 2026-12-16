"""Build a standalone Kaggle training notebook for one local detector.

Usage:
    uv run python scripts/build_kaggle_notebook.py --model fcos
    uv run python scripts/build_kaggle_notebook.py --model retinanet
    uv run python scripts/build_kaggle_notebook.py --model detr
    uv run python scripts/build_kaggle_notebook.py --model yolo26m
    uv run python scripts/build_kaggle_notebook.py --model faster_rcnn
    uv run python scripts/build_kaggle_notebook.py --model original
    uv run python scripts/build_kaggle_notebook.py --model improved
    uv run python scripts/build_kaggle_notebook.py --model all

Each generated notebook embeds all runtime `src/` Python modules and the model's
UA-DETRAC/SOICT config files directly as visible, editable cells loaded in memory via a custom
`MetaPathFinder`. On Kaggle, no `git clone`, private repo credentials, or external
`.py` files are needed — attach UA-DETRAC or SOICT, select GPU, and click Run All.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pprint
import textwrap
from dataclasses import dataclass
from pathlib import Path

SPLIT_CONFIG_ASSET = "configs/ua_detrac_split.json"


@dataclass(frozen=True)
class NotebookSpec:
    """Model-specific names, configs and Kaggle defaults for one training notebook."""

    model: str
    display_name: str
    ua_detrac_config: str
    soict_config: str
    experiment_id: str
    soict_experiment_id: str
    notebook_name: str
    requires_ultralytics: bool = False
    has_backbone_freeze_controls: bool = True
    default_optimizer: str = "sgd"
    default_infer_score_thresh: float = 0.30
    # Model-specific SETTINGS defaults (e.g. optimizer LR and schedule from the model's YAML).
    settings_overrides: tuple[tuple[str, object], ...] = ()
    # Optional human-readable description shown in improved small-object notebooks.
    improvement_summary: str = ""

    @property
    def config_assets(self) -> tuple[str, ...]:
        return (self.ua_detrac_config, self.soict_config, SPLIT_CONFIG_ASSET)


NOTEBOOK_SPECS = {
    "fcos": NotebookSpec(
        model="fcos",
        display_name="FCOS",
        ua_detrac_config="configs/experiments/fcos_r50_fpn.yaml",
        soict_config="configs/experiments/fcos_r50_fpn_soict.yaml",
        experiment_id="exp02_fcos_r50_fpn",
        soict_experiment_id="exp02_fcos_r50_fpn_soict",
        notebook_name="original/train_fcos_kaggle.ipynb",
    ),
    "retinanet": NotebookSpec(
        model="retinanet",
        display_name="RetinaNet",
        ua_detrac_config="configs/experiments/retinanet_r50_fpn.yaml",
        soict_config="configs/experiments/retinanet_r50_fpn_soict.yaml",
        experiment_id="exp05_retinanet_r50_fpn",
        soict_experiment_id="exp05_retinanet_r50_fpn_soict",
        notebook_name="original/train_retinanet_kaggle.ipynb",
    ),
    "faster_rcnn": NotebookSpec(
        model="faster_rcnn",
        display_name="Faster R-CNN",
        ua_detrac_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml",
        soict_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml",
        experiment_id="faster_rcnn_r50_fpn_imagenet_ua_detrac",
        soict_experiment_id="faster_rcnn_r50_fpn_imagenet_soict",
        notebook_name="original/train_faster_rcnn_kaggle.ipynb",
        # None resolves schedule and warmup from the active dataset YAML
        # (36k/3k/1k UA-DETRAC, 24k/2k/500 SOICT).
        settings_overrides=(
            ("max_iterations", None),
            ("validation_interval", None),
            ("checkpoint_interval", None),
            ("warmup_iters", None),
        ),
    ),
    "detr": NotebookSpec(
        model="detr",
        display_name="DETR",
        ua_detrac_config="configs/experiments/detr_r50.yaml",
        soict_config="configs/experiments/detr_r50_soict.yaml",
        experiment_id="exp03_detr_r50",
        soict_experiment_id="exp03_detr_r50_soict",
        notebook_name="original/train_detr_kaggle.ipynb",
        default_optimizer="adamw",
        # AdamW LR and schedule from configs/experiments/detr_r50.yaml.
        settings_overrides=(
            ("max_iterations", 20000),
            ("validation_interval", 2000),
            ("checkpoint_interval", 2000),
            ("lr", 0.0001),
        ),
    ),
    "yolo26m": NotebookSpec(
        model="yolo26m",
        display_name="YOLO26m",
        ua_detrac_config="configs/experiments/yolo26m.yaml",
        soict_config="configs/experiments/yolo26m_soict.yaml",
        experiment_id="yolo26m_ua_detrac_coco_backbone",
        soict_experiment_id="yolo26m_soict_coco_backbone",
        notebook_name="original/train_yolo26m_kaggle.ipynb",
        requires_ultralytics=True,
        has_backbone_freeze_controls=False,
        default_optimizer="musgd",
        default_infer_score_thresh=0.25,
        # None resolves schedule from the active dataset YAML (15k UA-DETRAC / 24k SOICT).
        settings_overrides=(
            ("max_iterations", None),
            ("validation_interval", None),
            ("checkpoint_interval", None),
            ("early_stopping_patience", None),
        ),
    ),
}

DEFAULT_SOICT_V2_KAGGLE_ROOT = (
    "/kaggle/input/datasets/phamduccuong05/soict-camera-split/SOICT_HACKATHON_DATA_ver2"
)

IMPROVED_NOTEBOOK_SPECS = {
    "fcos_p2": NotebookSpec(
        model="fcos",
        display_name="FCOS P2-P6",
        ua_detrac_config="configs/experiments/fcos_r50_fpn_p2.yaml",
        soict_config="configs/experiments/fcos_r50_fpn_p2_soict.yaml",
        experiment_id="exp02_fcos_r50_fpn_p2",
        soict_experiment_id="exp02_fcos_r50_fpn_p2_soict",
        notebook_name="improved/train_fcos_p2_kaggle.ipynb",
        settings_overrides=(
            ("dataset", "soict"),
            ("soict_data_root", DEFAULT_SOICT_V2_KAGGLE_ROOT),
            ("output_dir", "/kaggle/working/outputs/exp02_fcos_p2_soict_v2"),
            ("run_name", "fcos_p2_soict_v2_kaggle"),
            ("max_iterations", 15000),
            ("validation_interval", 1500),
            ("checkpoint_interval", 1500),
            ("warmup_iters", 500),
            ("early_stopping_patience", 5),
        ),
        improvement_summary=(
            "High-resolution P2-P6 FPN (stride 4, replacing P7, keeping 5 levels and center_sampling=1.5) "
            "for small vehicles (<32 px)."
        ),
    ),
    "retinanet_small_giou": NotebookSpec(
        model="retinanet",
        display_name="RetinaNet Small-Anchor + GIoU",
        ua_detrac_config="configs/experiments/retinanet_r50_fpn_small_giou.yaml",
        soict_config="configs/experiments/retinanet_r50_fpn_small_giou_soict.yaml",
        experiment_id="exp05_retinanet_r50_fpn_small_giou",
        soict_experiment_id="exp05_retinanet_r50_fpn_small_giou_soict",
        notebook_name="improved/train_retinanet_small_giou_kaggle.ipynb",
        settings_overrides=(
            ("dataset", "soict"),
            ("soict_data_root", DEFAULT_SOICT_V2_KAGGLE_ROOT),
            ("output_dir", "/kaggle/working/outputs/exp05_retinanet_small_giou_soict_v2"),
            ("run_name", "retinanet_small_giou_soict_v2_kaggle"),
            ("max_iterations", 15000),
            ("validation_interval", 1500),
            ("checkpoint_interval", 1500),
            ("warmup_iters", 500),
            ("early_stopping_patience", 5),
        ),
        improvement_summary=(
            "Smaller anchor octaves [16, 32, 64, 128, 256] + GIoU box loss "
            "(zero inference latency / VRAM overhead)."
        ),
    ),
    "faster_rcnn_small_nwd": NotebookSpec(
        model="faster_rcnn",
        display_name="Faster R-CNN Small-Anchor + GIoU/NWD + Multi-Scale",
        ua_detrac_config="configs/experiments/faster_rcnn_r50_fpn_small_nwd_ua_detrac.yaml",
        soict_config="configs/experiments/faster_rcnn_r50_fpn_small_nwd_soict.yaml",
        experiment_id="faster_rcnn_r50_fpn_small_nwd_ua_detrac",
        soict_experiment_id="faster_rcnn_r50_fpn_small_nwd_soict",
        notebook_name="improved/train_faster_rcnn_small_nwd_kaggle.ipynb",
        settings_overrides=(
            ("dataset", "soict"),
            ("soict_data_root", DEFAULT_SOICT_V2_KAGGLE_ROOT),
            ("output_dir", "/kaggle/working/outputs/faster_rcnn_small_nwd_soict_v2"),
            ("run_name", "faster_rcnn_small_nwd_soict_v2_kaggle"),
            ("max_iterations", 15000),
            ("validation_interval", 1500),
            ("checkpoint_interval", 1500),
            ("warmup_iters", 500),
            ("early_stopping_patience", 5),
            ("scale_jitter_prob", 0.5),
            ("scale_jitter_range", [0.8, 1.25]),
        ),
        improvement_summary=(
            "Small anchors [24..384] + hybrid GIoU+NWD RoI box loss (0.5/0.5, C=12.8) + "
            "Multi-Scale RandomScaleCrop [0.8, 1.25] (zero inference latency / VRAM overhead)."
        ),
    ),
    "yolo26m_small_nwd": NotebookSpec(
        model="yolo26m",
        display_name="YOLO26m CIoU/NWD + Multi-Scale",
        ua_detrac_config="configs/experiments/yolo26m_small_nwd.yaml",
        soict_config="configs/experiments/yolo26m_small_nwd_soict.yaml",
        experiment_id="yolo26m_small_nwd_ua_detrac",
        soict_experiment_id="yolo26m_small_nwd_soict",
        notebook_name="improved/train_yolo26m_small_nwd_kaggle.ipynb",
        requires_ultralytics=True,
        has_backbone_freeze_controls=False,
        default_optimizer="musgd",
        default_infer_score_thresh=0.25,
        settings_overrides=(
            ("dataset", "soict"),
            ("soict_data_root", DEFAULT_SOICT_V2_KAGGLE_ROOT),
            ("output_dir", "/kaggle/working/outputs/yolo26m_small_nwd_soict_v2"),
            ("run_name", "yolo26m_small_nwd_soict_v2_kaggle"),
            ("max_iterations", 15000),
            ("validation_interval", 1500),
            ("checkpoint_interval", 1500),
            ("warmup_iters", 500),
            ("early_stopping_patience", 5),
            ("scale_jitter_prob", 0.5),
            ("scale_jitter_range", [0.8, 1.25]),
        ),
        improvement_summary=(
            "Hybrid CIoU+NWD box loss (0.5/0.5, C=12.8 on both O2M/O2O branches) + "
            "Multi-Scale RandomScaleCrop [0.8, 1.25], keeping P3-P5 architecture (zero inference latency overhead)."
        ),
    ),
}

ALL_NOTEBOOK_SPECS = {**NOTEBOOK_SPECS, **IMPROVED_NOTEBOOK_SPECS}

# Epoch estimate quoted in the notebook text: 15,000 iterations ≈ 8.9 epochs
# at train_stride=10 and train_batch_size=4.
EPOCHS_PER_ITERATION = 8.9 / 15000

DEPENDENCY_SOURCE = r'''
# Keep Kaggle's preinstalled CUDA torch/torchvision stack untouched.
# Install only missing lightweight packages (e.g. pycocotools) into a private
# temporary directory so /kaggle/working stays clean of pip artifacts.
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torchvision

print(f"Python      : {sys.version.split()[0]}")
print(f"PyTorch     : {torch.__version__}")
print(f"Torchvision : {torchvision.__version__}")
print(f"CUDA avail  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"VRAM        : {total_gb:.2f} GiB")
    subprocess.run(["nvidia-smi"], check=False)

DEPENDENCY_ROOT = Path(tempfile.gettempdir()) / "vd_runtime_deps"
if DEPENDENCY_ROOT.is_dir() and str(DEPENDENCY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPENDENCY_ROOT))


def ensure_notebook_dependencies():
    probes = {
        "pyyaml": "import yaml",
        "pycocotools==2.0.11": "from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval",
        "matplotlib": "import matplotlib",
        "pillow": "from PIL import Image",
        "numpy": "import numpy",
    }
    missing = []
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(DEPENDENCY_ROOT), env.get("PYTHONPATH", "")])
    for package, probe in probes.items():
        run = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
        if run.returncode:
            missing.append(package)
    if missing:
        print("Installing missing packages into temp runtime dir:", missing)
        DEPENDENCY_ROOT.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--upgrade",
            "--target",
            str(DEPENDENCY_ROOT),
            *missing,
        ]
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "Could not install optional dependencies. Enable Kaggle Internet "
                "or pre-populate DEPENDENCY_ROOT with wheels, then restart and Run All."
            ) from error
        if str(DEPENDENCY_ROOT) not in sys.path:
            sys.path.insert(0, str(DEPENDENCY_ROOT))
        importlib.invalidate_caches()
    from pycocotools.coco import COCO  # noqa: F401
    import yaml  # noqa: F401

    print("Dependencies ready (pycocotools + PyYAML OK; Kaggle torch/torchvision untouched).")


ensure_notebook_dependencies()
'''

YOLO_DEPENDENCY_EXTRA_SOURCE = r'''

def ensure_yolo26m_ultralytics():
    """Ensure Ultralytics is importable for MuSGD and reading the official yolo26m.pt backbone."""
    probe = "from ultralytics.nn.tasks import torch_safe_load; from ultralytics.optim.muon import MuSGD"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(DEPENDENCY_ROOT), env.get("PYTHONPATH", "")])
    if subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True).returncode == 0:
        print("Ultralytics ready (MuSGD + torch_safe_load OK).")
        return

    DEPENDENCY_ROOT.mkdir(parents=True, exist_ok=True)
    input_root = Path("/kaggle/input")
    wheels = sorted(input_root.rglob("ultralytics*.whl")) if input_root.is_dir() else []
    if wheels:
        print("Installing attached Ultralytics wheel into temp runtime dir:", wheels[0])
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-index",
                "--no-deps",
                "--upgrade",
                "--target",
                str(DEPENDENCY_ROOT),
                str(wheels[0]),
            ]
        )
    else:
        installed = False
        for spec in ("ultralytics==8.4.231", "ultralytics>=8.4.0"):
            print(f"Installing {spec} (--no-deps) into temp runtime dir...")
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-deps",
                    "--upgrade",
                    "--target",
                    str(DEPENDENCY_ROOT),
                    spec,
                ]
            )
            if run.returncode == 0:
                installed = True
                break
        if not installed:
            raise RuntimeError(
                "Could not install ultralytics for MuSGD / yolo26m.pt loader. "
                "Enable Kaggle Internet or attach ultralytics-8.4.231-py3-none-any.whl."
            )

    if str(DEPENDENCY_ROOT) not in sys.path:
        sys.path.insert(0, str(DEPENDENCY_ROOT))
    importlib.invalidate_caches()
    check = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    if check.returncode != 0:
        raise RuntimeError(
            "Ultralytics installed but MuSGD / torch_safe_load probe failed:\n"
            + (check.stderr or check.stdout)
        )
    print("Ultralytics ready (MuSGD + torch_safe_load OK).")


ensure_yolo26m_ultralytics()
'''

YOLO_DEPENDENCY_SOURCE = DEPENDENCY_SOURCE + YOLO_DEPENDENCY_EXTRA_SOURCE

MODULE_SETUP_SOURCE = r'''
# Register one notebook cell as one importable Python module.
# Module bodies stay visible, editable Python (no opaque base64/quoted blobs).
import hashlib
from IPython.core.magic import register_cell_magic

EMBEDDED_SOURCES = {
    name: dict(item, source="")
    for name, item in EXPECTED_SOURCE_MANIFEST.items()
    if item["path"] is None
}


@register_cell_magic
def vd_module(line, cell):
    name = line.strip()
    if name not in EXPECTED_SOURCE_MANIFEST:
        raise ValueError(f"Unknown VehicleDetection module: {name}")
    item = EXPECTED_SOURCE_MANIFEST[name]
    if cell.endswith("\n") and hashlib.sha256(cell[:-1].encode()).hexdigest() == item["sha256"]:
        cell = cell[:-1]
    filename = "/__vd_embedded__/" + (item["path"] or name.replace(".", "/") + "/__init__.py")
    compile(cell, filename, "exec")
    EMBEDDED_SOURCES[name] = dict(item, source=cell, sha256=hashlib.sha256(cell.encode()).hexdigest())


print("Module magic %%vd_module ready. Run all module cells, then run the loader cell.")
'''

LOADER_CORE_SOURCE = r'''
# Register embedded source cells as real Python modules in memory (no git clone)
# and materialize the two tiny YAML/JSON config files into a temp directory.
import importlib.abc
import importlib.util
import linecache
import sys
import tempfile
from pathlib import Path


class EmbeddedProjectFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _vd_embedded_finder = True

    def __init__(self, sources):
        self.sources = sources

    def find_spec(self, fullname, path=None, target=None):
        item = self.sources.get(fullname)
        if item is None:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=item["is_package"])

    def create_module(self, spec):
        return None

    def get_source(self, fullname):
        return self.sources[fullname]["source"]

    def get_filename(self, fullname):
        item = self.sources[fullname]
        path = item["path"] or fullname.replace(".", "/") + "/__init__.py"
        return "/__vd_embedded__/" + path

    def exec_module(self, module):
        source = self.get_source(module.__name__)
        filename = self.get_filename(module.__name__)
        module.__file__ = filename
        module.__embedded_vd__ = True
        if self.sources[module.__name__]["is_package"]:
            module.__path__ = [filename.rsplit("/", 1)[0]]
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, "exec"), module.__dict__)


def install_embedded_project(sources):
    sys.meta_path[:] = [
        finder for finder in sys.meta_path if not getattr(finder, "_vd_embedded_finder", False)
    ]
    for name in sorted(sources, key=len, reverse=True):
        sys.modules.pop(name, None)
    finder = EmbeddedProjectFinder(sources)
    sys.meta_path.insert(0, finder)
    return finder


missing_modules = sorted(set(EXPECTED_SOURCE_MANIFEST) - set(EMBEDDED_SOURCES))
if missing_modules:
    raise RuntimeError(
        "Run all %%vd_module cells before this loader cell. Missing: " + ", ".join(missing_modules)
    )

install_embedded_project(EMBEDDED_SOURCES)
SOURCE_MANIFEST = {
    name: {key: value for key, value in item.items() if key != "source"}
    for name, item in EMBEDDED_SOURCES.items()
}

EMBEDDED_CONFIG_ROOT = Path(tempfile.gettempdir()) / "vd_embedded_configs"
CONFIG_PATHS = {}
for rel_path, content in EMBEDDED_CONFIGS.items():
    target_path = EMBEDDED_CONFIG_ROOT / rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8")
    CONFIG_PATHS[rel_path] = target_path
'''

# Training notebooks also bind the model's base config; other notebooks reuse the core.
LOADER_SOURCE = LOADER_CORE_SOURCE + r'''
BASE_CONFIG_PATH = CONFIG_PATHS["__UA_DETRAC_CONFIG__"]
SPLIT_CONFIG_PATH = CONFIG_PATHS["__SPLIT_CONFIG__"]

print(
    f"Loaded {len(EMBEDDED_SOURCES)} embedded modules and {len(CONFIG_PATHS)} config files; "
    "no git clone or external checkout required."
)
'''


def build_default_settings(spec: NotebookSpec) -> dict:
    """Default Kaggle run settings, with the model's own overrides applied last."""
    settings: dict = {
        "dataset": "ua_detrac",  # "ua_detrac" or "soict"
        "data_root": "/kaggle/input/datasets/bratjay/ua-detrac-orig",
        "soict_data_root": None,  # None = auto-detect single SOICT dataset in /kaggle/input; or set explicit path
        "output_dir": None,  # None = /kaggle/working/outputs/<experiment_id_for_dataset>
        "run_name": None,  # None = <preset_run_name>_kaggle
        "smoke_test": False,
        "resume": None,
        "device": "auto",
        "seed": 42,
        # Schedule (None = use active dataset YAML preset; override with int if needed)
        "max_iterations": 15000,
        "validation_interval": 1500,
        "checkpoint_interval": 1500,
        "log_interval": 50,
        "timing_iters": 50,
        # Dataset & DataLoader (None stride = auto per dataset: ua_detrac -> 10/10/10, soict -> 1/1/1)
        "train_stride": None,
        "val_stride": None,
        "test_stride": None,
        "mask_ignored_on_train": True,
        "train_batch_size": 4,
        "eval_batch_size": 4,
        "num_workers": 0,
        # Model & optimization
        "pretrained_backbone": True,
    }
    if spec.has_backbone_freeze_controls:
        settings["trainable_backbone_layers"] = 3
        settings["freeze_backbone_bn"] = True
    else:
        settings["backbone_weights"] = None
    settings.update(
        {
            "optimizer": spec.default_optimizer,
            "lr": 0.005,
            "warmup_iters": 500,
            "amp_enabled": True,
            "early_stopping_patience": 5,
            # Train-only augmentation
            "augment_enabled": True,
            "horizontal_flip_prob": 0.5,
            "color_jitter_prob": 0.8,
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "blur_prob": 0.0,
            "grayscale_prob": 0.0,
            # Post-training evaluation & visual inspection
            "run_test_eval": True,
            "infer_score_thresh": spec.default_infer_score_thresh,
            "num_visual_samples": 4,
        }
    )
    settings.update(dict(spec.settings_overrides))
    return settings


PREFLIGHT_SOURCE = r'''
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

from IPython.display import Image as IPyImage
from IPython.display import display
from PIL import Image, ImageDraw
import torch

from src.config import load_experiment_config
from src.data import build_dataloaders, resolve_soict_root

MODEL_ARCH = "__MODEL_KEY__"
DEFAULT_UA_DETRAC_ROOT = "/kaggle/input/datasets/bratjay/ua-detrac-orig"
DEFAULT_DATASET_STRIDES = {
    "ua_detrac": {"train_stride": 10, "val_stride": 10, "test_stride": 10},
    "soict": {"train_stride": 1, "val_stride": 1, "test_stride": 1},
}


def is_valid_ua_detrac_root(candidate: Path) -> bool:
    required = (
        "DETRAC-Images",
        "DETRAC-Train-Annotations-XML",
        "DETRAC-Test-Annotations-XML",
    )
    return all((candidate / name / name).is_dir() or (candidate / name).is_dir() for name in required)


def resolve_ua_detrac_root(configured_root, search_base: Path = Path("/kaggle/input")) -> Path:
    if configured_root is not None:
        candidate = Path(configured_root)
        if is_valid_ua_detrac_root(candidate):
            return candidate
        raise FileNotFoundError(
            f"Invalid UA-DETRAC root: {candidate}. Expected DETRAC-Images, "
            "DETRAC-Train-Annotations-XML, and DETRAC-Test-Annotations-XML (flat or doubled Kaggle folders)."
        )
    for candidate in (
        search_base / "datasets" / "bratjay" / "ua-detrac-orig",
        search_base / "ua-detrac-orig",
        search_base,
    ):
        if is_valid_ua_detrac_root(candidate):
            return candidate
    if search_base.is_dir():
        queue = [(search_base, 0)]
        while queue:
            current, depth = queue.pop(0)
            if is_valid_ua_detrac_root(current):
                return current
            if depth >= 5:
                continue
            for child in sorted(current.iterdir()):
                if child.is_dir() and child.name != "DETRAC-Images":
                    queue.append((child, depth + 1))
    raise FileNotFoundError(
        "Could not locate UA-DETRAC under /kaggle/input. Attach dataset 'bratjay/ua-detrac-orig' "
        "or set SETTINGS['data_root'] explicitly."
    )


def is_direct_soict_root(candidate: Path) -> bool:
    has_train = (candidate / "train" / "_annotations.coco.json").is_file()
    has_val = (
        (candidate / "valid" / "_annotations.coco.json").is_file()
        or (candidate / "val" / "_annotations.coco.json").is_file()
    )
    return has_train and has_val


def resolve_kaggle_soict_root(configured_root, search_base: Path = Path("/kaggle/input")) -> Path:
    if configured_root is not None:
        return resolve_soict_root(configured_root)
    found: list[Path] = []
    seen: set[Path] = set()
    if search_base.is_dir():
        queue = [(search_base, 0)]
        while queue:
            current, depth = queue.pop(0)
            if is_direct_soict_root(current):
                resolved = current.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
                continue
            if depth >= 5:
                continue
            for child in sorted(current.iterdir()):
                if child.is_dir():
                    queue.append((child, depth + 1))
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        options = "\n  - ".join(str(path) for path in found)
        raise RuntimeError(
            "Found multiple SOICT COCO datasets under /kaggle/input:\n  - "
            + options
            + "\nSet SETTINGS['soict_data_root'] explicitly so you never mix v1 and v2."
        )
    raise FileNotFoundError(
        "Could not locate a SOICT COCO dataset under /kaggle/input. Attach your SOICT dataset "
        "(e.g. SOICT_HACKATHON_DATA_ver2) or set SETTINGS['soict_data_root'] explicitly."
    )


def resolve_yolo26m_backbone_weights(
    configured_weights,
    search_base: Path = Path("/kaggle/input"),
) -> Path:
    from src.models.yolo26m.pretrained_backbone import CHECKPOINT_SHA256, CHECKPOINT_URL

    def _sha256_ok(path: Path) -> bool:
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT_SHA256

    if configured_weights is not None:
        candidate = Path(configured_weights).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"Configured YOLO26m backbone weights not found: {candidate}")
        return candidate

    if search_base.is_dir():
        matches = sorted(path for path in search_base.rglob("yolo26m.pt") if path.is_file())
        if matches:
            return matches[0]

    cache_path = Path(tempfile.gettempdir()) / "vd_weights" / "yolo26m.pt"
    if _sha256_ok(cache_path):
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    print(f"Downloading official YOLO26m COCO backbone weights -> {cache_path} ...")
    try:
        urllib.request.urlretrieve(CHECKPOINT_URL, tmp_path)
        if not _sha256_ok(tmp_path):
            raise ValueError(f"Downloaded {CHECKPOINT_URL} failed SHA-256 verification")
        tmp_path.replace(cache_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return cache_path


def fmt_override(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    return str(value)


def resolve_stride(settings: dict, dataset_name: str, key: str) -> int:
    value = settings.get(key)
    return int(DEFAULT_DATASET_STRIDES[dataset_name][key] if value is None else value)


def build_overrides(
    settings: dict,
    base_config,
    dataset_name: str,
    dataset_root: Path,
    split_config: Path | None,
    backbone_weights: Path | None = None,
) -> list[str]:
    smoke = bool(settings.get("smoke_test", False))
    max_iters = (
        10
        if smoke
        else int(
            base_config.training.max_iterations
            if settings.get("max_iterations") is None
            else settings["max_iterations"]
        )
    )
    val_interval = (
        5
        if smoke
        else int(
            base_config.training.validation_interval
            if settings.get("validation_interval") is None
            else settings["validation_interval"]
        )
    )
    ckpt_interval = (
        5
        if smoke
        else int(
            base_config.training.checkpoint.interval
            if settings.get("checkpoint_interval") is None
            else settings["checkpoint_interval"]
        )
    )
    log_interval = 2 if smoke else int(settings["log_interval"])
    timing_iters = 5 if smoke else int(settings["timing_iters"])
    warmup_iters = (
        2
        if smoke
        else int(
            base_config.training.scheduler.warmup_iters
            if settings.get("warmup_iters") is None
            else settings["warmup_iters"]
        )
    )
    patience = (
        0
        if smoke
        else int(
            base_config.training.early_stopping.patience
            if settings.get("early_stopping_patience") is None
            else settings["early_stopping_patience"]
        )
    )
    base_run_name = settings.get("run_name") or f"{base_config.run_name}_kaggle"
    run_name = f"{base_run_name}_smoke" if smoke else str(base_run_name)
    out_dir = (
        Path(settings["output_dir"])
        if settings.get("output_dir")
        else Path("/kaggle/working/outputs") / base_config.experiment_id
    )
    if smoke:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")

    train_stride = resolve_stride(settings, dataset_name, "train_stride")
    val_stride = resolve_stride(settings, dataset_name, "val_stride")
    test_stride = resolve_stride(settings, dataset_name, "test_stride")
    optimizer_name = settings.get("optimizer") or base_config.training.optimizer.name

    overrides = [
        f"run_name={fmt_override(run_name)}",
        f"seed={int(settings['seed'])}",
        f"device={fmt_override(str(settings['device']))}",
        f"output_dir={fmt_override(out_dir.as_posix())}",
        f"data.dataset={fmt_override(dataset_name)}",
        f"data.root={fmt_override(dataset_root.as_posix())}",
        f"data.train_stride={train_stride}",
        f"data.val_stride={val_stride}",
        f"data.test_stride={test_stride}",
        f"data.mask_ignored_on_train={fmt_override(bool(settings['mask_ignored_on_train']) and dataset_name == 'ua_detrac')}",
        f"data.augment_enabled={fmt_override(bool(settings['augment_enabled']))}",
        f"data.horizontal_flip_prob={float(settings['horizontal_flip_prob'])}",
        f"data.color_jitter_prob={float(settings['color_jitter_prob'])}",
        f"data.brightness={float(settings['brightness'])}",
        f"data.contrast={float(settings['contrast'])}",
        f"data.saturation={float(settings['saturation'])}",
        f"data.blur_prob={float(settings['blur_prob'])}",
        f"data.grayscale_prob={float(settings['grayscale_prob'])}",
        f"loader.train_batch_size={int(settings['train_batch_size'])}",
        f"loader.eval_batch_size={int(settings['eval_batch_size'])}",
        f"loader.num_workers={int(settings['num_workers'])}",
        "model.pretrained=false",
        f"model.pretrained_backbone={fmt_override(bool(settings['pretrained_backbone']))}",
        f"training.max_iterations={max_iters}",
        f"training.validation_interval={val_interval}",
        f"training.amp_enabled={fmt_override(bool(settings['amp_enabled']))}",
        f"training.optimizer.name={fmt_override(str(optimizer_name))}",
        f"training.optimizer.lr={float(settings['lr'])}",
        f"training.scheduler.warmup_iters={warmup_iters}",
        f"training.early_stopping.patience={patience}",
        f"training.checkpoint.interval={ckpt_interval}",
        "training.checkpoint.save_best=true",
        "training.checkpoint.save_final=true",
        f"training.logging.log_interval={log_interval}",
        f"training.logging.timing_iters={timing_iters}",
    ]
    if "trainable_backbone_layers" in settings:
        overrides.append(
            f"model.trainable_backbone_layers={fmt_override(settings['trainable_backbone_layers'])}"
        )
    if "freeze_backbone_bn" in settings:
        overrides.append(
            f"model.extra.freeze_backbone_bn={fmt_override(bool(settings['freeze_backbone_bn']))}"
        )
    if settings.get("scale_jitter_prob") is not None:
        overrides.append(f"data.scale_jitter_prob={float(settings['scale_jitter_prob'])}")
    if settings.get("scale_jitter_range") is not None:
        lo, hi = settings["scale_jitter_range"]
        overrides.append(f"data.scale_jitter_range=[{float(lo)},{float(hi)}]")
    if backbone_weights is not None:
        overrides.append(f"model.weights={fmt_override(backbone_weights.as_posix())}")
    if split_config is not None:
        overrides.append(f"data.split_config={fmt_override(split_config.as_posix())}")
    return overrides


DATASET_NAME = str(SETTINGS.get("dataset", "ua_detrac")).strip().lower()
if DATASET_NAME == "ua_detrac":
    BASE_CONFIG_PATH = CONFIG_PATHS["__UA_DETRAC_CONFIG__"]
    DATASET_ROOT = resolve_ua_detrac_root(SETTINGS.get("data_root"))
    ACTIVE_SPLIT_CONFIG = SPLIT_CONFIG_PATH
elif DATASET_NAME == "soict":
    BASE_CONFIG_PATH = CONFIG_PATHS["__SOICT_CONFIG__"]
    configured_soict = SETTINGS.get("soict_data_root")
    if configured_soict is None and SETTINGS.get("data_root") not in (None, DEFAULT_UA_DETRAC_ROOT):
        configured_soict = SETTINGS.get("data_root")
    DATASET_ROOT = resolve_kaggle_soict_root(configured_soict)
    ACTIVE_SPLIT_CONFIG = None
else:
    raise ValueError(f"Unsupported SETTINGS['dataset']={DATASET_NAME!r}; use 'ua_detrac' or 'soict'.")

BACKBONE_WEIGHTS_PATH = None
if (
    MODEL_ARCH == "yolo26m"
    and bool(SETTINGS.get("pretrained_backbone", True))
    and SETTINGS.get("resume") is None
):
    BACKBONE_WEIGHTS_PATH = resolve_yolo26m_backbone_weights(SETTINGS.get("backbone_weights"))

BASE_CONFIG = load_experiment_config(BASE_CONFIG_PATH)
COMMON_OVERRIDES = build_overrides(
    SETTINGS,
    BASE_CONFIG,
    DATASET_NAME,
    DATASET_ROOT,
    ACTIVE_SPLIT_CONFIG,
    backbone_weights=BACKBONE_WEIGHTS_PATH,
)
CONFIG = load_experiment_config(BASE_CONFIG_PATH, overrides=COMMON_OVERRIDES)

OUTPUT_DIR = Path(CONFIG.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "source_manifest.json").write_text(
    json.dumps(SOURCE_MANIFEST, indent=2) + "\n", encoding="utf-8"
)

CHECKPOINT_DIR = OUTPUT_DIR / CONFIG.training.checkpoint.dir_name
BEST_WEIGHTS_PATH = CHECKPOINT_DIR / "best_weights.pth"
LAST_WEIGHTS_PATH = CHECKPOINT_DIR / "final_weights.pth"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pth"

# Preserve CPU RNG so preflight preview cannot alter training randomness.
_rng_before_preflight = torch.random.get_rng_state()
try:
    loaders = build_dataloaders(CONFIG)
    train_images = len(loaders.train.dataset)
    val_images = len(loaders.val.dataset)
    test_images = len(loaders.test.dataset) if loaders.test is not None else 0
    iters_per_epoch = len(loaders.train)
    approx_epochs = CONFIG.training.max_iterations / iters_per_epoch

    print(f"MODEL         : {CONFIG.model.architecture} ({CONFIG.model.variant}) | optimizer={CONFIG.training.optimizer.name}")
    active_improvements = []
    if CONFIG.model.extra.get("use_p2"):
        active_improvements.append("FPN=P2-P6(stride4)")
    if CONFIG.model.extra.get("box_loss") not in (None, "smooth_l1"):
        active_improvements.append(f"box_loss={CONFIG.model.extra['box_loss']}")
    if CONFIG.model.extra.get("roi_box_loss") not in (None, "smooth_l1"):
        active_improvements.append(
            f"roi_box_loss={CONFIG.model.extra['roi_box_loss']}(nwd={CONFIG.model.extra.get('nwd_weight', 0.5)})"
        )
    if CONFIG.model.extra.get("anchor_preset") == "small":
        active_improvements.append("anchor_preset=small[24..384]")
    if CONFIG.model.extra.get("anchor_base_sizes") == [16, 32, 64, 128, 256]:
        active_improvements.append("anchors=[16..256]")
    if float(CONFIG.model.extra.get("nwd_weight", 0.0)) > 0 and CONFIG.model.architecture == "yolo26m":
        active_improvements.append(f"CIoU+NWD(w={CONFIG.model.extra['nwd_weight']})")
    if CONFIG.data.scale_jitter_prob > 0:
        active_improvements.append(
            f"scale_jitter(p={CONFIG.data.scale_jitter_prob}, range={list(CONFIG.data.scale_jitter_range)})"
        )
    if active_improvements:
        print("IMPROVEMENTS  : " + " | ".join(active_improvements))
    print(f"DATASET       : {DATASET_NAME} @ {DATASET_ROOT}")
    print(f"STRIDES       : train={CONFIG.data.train_stride}, val={CONFIG.data.val_stride}, test={CONFIG.data.test_stride}")
    print(f"CLASSES       : {list(CONFIG.model.class_names)}")
    if BACKBONE_WEIGHTS_PATH is not None:
        print(f"BACKBONE      : {BACKBONE_WEIGHTS_PATH}")
    print(f"OUTPUT_DIR    : {OUTPUT_DIR}")
    print(f"Device / AMP  : {CONFIG.resolve_device()} / amp={CONFIG.training.amp_enabled}")
    print(
        f"Schedule      : max_iterations={CONFIG.training.max_iterations:,} (≈ {approx_epochs:.2f} epochs), "
        f"val_interval={CONFIG.training.validation_interval:,}, "
        f"ckpt_interval={CONFIG.training.checkpoint.interval:,}, "
        f"patience={CONFIG.training.early_stopping.patience}"
    )
    test_batches = len(loaders.test) if loaders.test is not None else 0
    print(
        f"Dataset sizes : train={train_images:,} ({iters_per_epoch:,} batches/epoch) | "
        f"val={val_images:,} ({len(loaders.val):,} batches) | "
        f"test={test_images:,} ({test_batches:,} batches)"
    )

    # Render 2 train samples to visually confirm data & boxes.
    preview_count = min(2, train_images)
    tiles = []
    for idx in range(preview_count):
        img_t, tgt = loaders.train.dataset[idx]
        arr = (img_t.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).round().astype("uint8")
        tile = Image.fromarray(arr)
        draw = ImageDraw.Draw(tile)
        if "ignored_regions" in tgt:
            for box in tgt["ignored_regions"].tolist():
                draw.rectangle(box, outline="#ffd700", width=2)
        for box, lbl in zip(tgt["boxes"].tolist(), tgt["labels"].tolist()):
            draw.rectangle(box, outline="#00e676", width=2)
            draw.text((box[0] + 2, max(0, box[1] - 12)), CONFIG.model.class_names[lbl], fill="#00e676")
        tiles.append(tile.resize((480, 270)))
    if tiles:
        sheet = Image.new("RGB", (480 * len(tiles), 270))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (i * 480, 0))
        preview_path = OUTPUT_DIR / "train_data_preview.png"
        sheet.save(preview_path)
        display(IPyImage(filename=str(preview_path)))
    del loaders
finally:
    torch.random.set_rng_state(_rng_before_preflight)
'''

TRAIN_SOURCE = r'''
import gc
import json
import shutil
from pathlib import Path

import torch

from src.cli.train import main as train_main

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# When resuming from a read-only previous Kaggle session output, carry over
# best_weights.pth and training_history.jsonl so best weights & curves stay intact.
RESUME_PATH = SETTINGS.get("resume")
if RESUME_PATH is not None:
    resume_file = Path(RESUME_PATH)
    if not resume_file.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_file}")
    prev_ckpt_dir = resume_file.parent
    prev_out_dir = prev_ckpt_dir.parent
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    prev_best = prev_ckpt_dir / "best_weights.pth"
    if prev_best.is_file() and prev_best.resolve() != BEST_WEIGHTS_PATH.resolve() and not BEST_WEIGHTS_PATH.exists():
        shutil.copy2(prev_best, BEST_WEIGHTS_PATH)
        print(f"Copied previous best weights -> {BEST_WEIGHTS_PATH}")
    if CONFIG.training.logging.history_file:
        prev_hist = prev_out_dir / CONFIG.training.logging.history_file
        dst_hist = OUTPUT_DIR / CONFIG.training.logging.history_file
        if prev_hist.is_file() and prev_hist.resolve() != dst_hist.resolve() and not dst_hist.exists():
            shutil.copy2(prev_hist, dst_hist)
            print(f"Copied previous training history -> {dst_hist}")

train_argv = ["--config", str(BASE_CONFIG_PATH)]
for item in COMMON_OVERRIDES:
    train_argv.extend(["--override", item])
if RESUME_PATH is not None:
    train_argv.extend(["--resume", str(RESUME_PATH)])

exit_code = train_main(train_argv)
assert exit_code == 0, f"Training failed with exit code {exit_code}"

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

summary = json.loads((OUTPUT_DIR / "run_summary.json").read_text(encoding="utf-8"))
print("\n=== Training Run Summary ===")
print(json.dumps(summary, indent=2))
print("\n=== Saved Weight Artifacts ===")
for label, path in (
    ("Best weights   ", BEST_WEIGHTS_PATH),
    ("Last weights   ", LAST_WEIGHTS_PATH),
    ("Last checkpoint", LAST_CHECKPOINT_PATH),
):
    if path.is_file():
        print(f"  {label}: {path} ({path.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        print(f"  {label}: NOT FOUND ({path})")
'''

CURVES_SOURCE = r'''
import json

from IPython.display import Image as IPyImage
from IPython.display import display

curves_path = OUTPUT_DIR / (CONFIG.training.logging.plot_file or "training_curves.png")
if curves_path.is_file():
    display(IPyImage(filename=str(curves_path)))
else:
    print(f"Training curves image not found at {curves_path}")

history_path = OUTPUT_DIR / (CONFIG.training.logging.history_file or "training_history.jsonl")
if history_path.is_file():
    rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [row for row in rows if row.get("event") == "validation"]
    if val_rows:
        print(f"\nValidation history during training ({len(val_rows)} checkpoints):")
        print(
            f"{'Iter':>8} | {'mAP':>7} | {'AP50':>7} | {'AP75':>7} | "
            f"{'AP_S':>7} | {'AP_M':>7} | {'AP_L':>7} | {'mAR':>7}"
        )
        print("-" * 74)
        for row in val_rows:
            m = row.get("metrics", {})

            def _f(key):
                v = m.get(key)
                return f"{v:.4f}" if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else "   N/A"

            print(
                f"{row['global_step']:>8} | {_f('map'):>7} | {_f('map_50'):>7} | {_f('map_75'):>7} | "
                f"{_f('map_small'):>7} | {_f('map_medium'):>7} | {_f('map_large'):>7} | {_f('mar_100'):>7}"
            )
'''

EVAL_SOURCE = r'''
import gc
import json
from pathlib import Path

import torch

from src.cli.evaluate import main as evaluate_main


def run_eval(weights_path: Path, split: str, output_json: Path) -> dict:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    argv = [
        "--config",
        str(BASE_CONFIG_PATH),
        "--weights",
        str(weights_path),
        "--split",
        split,
        "--output",
        str(output_json),
    ]
    for item in COMMON_OVERRIDES:
        argv.extend(["--override", item])
    rc = evaluate_main(argv)
    assert rc == 0, f"Evaluation failed with exit code {rc}"
    return json.loads(output_json.read_text(encoding="utf-8"))


eval_targets = []
if BEST_WEIGHTS_PATH.is_file():
    eval_targets.append(("best_weights", BEST_WEIGHTS_PATH, OUTPUT_DIR / "eval_val_best.json"))
if LAST_WEIGHTS_PATH.is_file():
    eval_targets.append(("last_weights", LAST_WEIGHTS_PATH, OUTPUT_DIR / "eval_val_last.json"))

val_results = {}
for tag, w_path, out_json in eval_targets:
    print(f"\n========== Evaluating {tag} on val ({w_path.name}) ==========")
    val_results[tag] = run_eval(w_path, "val", out_json)
    report_txt = out_json.with_suffix(".report.txt")
    if report_txt.is_file():
        print(report_txt.read_text(encoding="utf-8"))

if val_results:
    print("\n=== Final Validation Comparison (Best vs Last Weights) ===")
    print(
        f"{'Checkpoint':<14} | {'mAP':>7} | {'AP50':>7} | {'AP75':>7} | "
        f"{'AP_S':>7} | {'AP_M':>7} | {'AP_L':>7} | {'mAR':>7}"
    )
    print("-" * 78)
    for tag, res in val_results.items():

        def _f(key):
            v = res.get(key, -1.0)
            return f"{v:.4f}" if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else "   N/A"

        print(
            f"{tag:<14} | {_f('map'):>7} | {_f('map_50'):>7} | {_f('map_75'):>7} | "
            f"{_f('map_small'):>7} | {_f('map_medium'):>7} | {_f('map_large'):>7} | {_f('mar_100'):>7}"
        )

if SETTINGS.get("run_test_eval", False):
    chosen = BEST_WEIGHTS_PATH if BEST_WEIGHTS_PATH.is_file() else LAST_WEIGHTS_PATH
    test_json = OUTPUT_DIR / "eval_test_best.json"
    print(f"\n========== Evaluating {chosen.name} on test split ==========")
    test_results = run_eval(chosen, "test", test_json)
    print(test_json.with_suffix(".report.txt").read_text(encoding="utf-8"))
else:
    print("\nTest split evaluation skipped (set SETTINGS['run_test_eval'] = True when finalized).")
'''

INFER_SOURCE = r'''
import matplotlib.pyplot as plt
from PIL import Image

from src.data import build_dataloaders
from src.inference import DetectorPredictor

chosen_weights = BEST_WEIGHTS_PATH if BEST_WEIGHTS_PATH.is_file() else LAST_WEIGHTS_PATH
predictor = DetectorPredictor.from_config(CONFIG, weights_path=chosen_weights)

val_dataset = build_dataloaders(CONFIG).val.dataset
num_samples = int(SETTINGS.get("num_visual_samples", 4))
score_thresh = float(SETTINGS.get("infer_score_thresh", 0.30))
count = min(num_samples, len(val_dataset))
step = max(1, len(val_dataset) // max(1, count))
sample_indices = [min(i * step, len(val_dataset) - 1) for i in range(count)]

vis_dir = OUTPUT_DIR / "val_samples"
vis_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(16, 9))
axes_list = list(axes.flat)
for ax, idx in zip(axes_list, sample_indices):
    _, target = val_dataset[idx]
    with Image.open(target["image_path"]) as src_img:
        pil_img = src_img.convert("RGB")
    annotated, pred = predictor.predict_image(pil_img, score_thresh=score_thresh)
    out_file = vis_dir / f"{target['video_id']}_frame{target['frame_num']:05d}.png"
    annotated.save(out_file)
    ax.imshow(annotated)
    ax.set_title(f"{target['video_id']} | frame {target['frame_num']} | dets={len(pred.boxes)}")
    ax.axis("off")
for unused in axes_list[len(sample_indices) :]:
    unused.set_visible(False)

plt.tight_layout()
plt.show()
print(f"Saved {len(sample_indices)} sample predictions to {vis_dir}")
'''

ARTIFACTS_SOURCE = r'''
print(f"Saved artifacts inside {OUTPUT_DIR}:\n")
for path in sorted(OUTPUT_DIR.rglob("*")):
    if path.is_file():
        rel = path.relative_to(OUTPUT_DIR)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {str(rel):<50} {size_mb:>8.2f} MB")
'''

BENCHMARK_SOURCE = r'''
import json
from time import perf_counter

import torch

from src.data import build_dataloaders
from src.evaluation.model_benchmark import (
    count_parameters,
    hardware_info,
    latency_stats,
    measure_gflops,
    release_cuda_memory,
)
from src.inference import DetectorPredictor

release_cuda_memory()
chosen_weights = BEST_WEIGHTS_PATH if BEST_WEIGHTS_PATH.is_file() else LAST_WEIGHTS_PATH
device = torch.device(CONFIG.resolve_device())
predictor = DetectorPredictor.from_config(CONFIG, weights_path=chosen_weights, device=device)
model = predictor.model
model.eval()

loaders = build_dataloaders(CONFIG)
bench_split = "test" if loaders.test is not None else "val"
bench_dataset = loaders.test.dataset if loaders.test is not None else loaders.val.dataset
smoke = bool(SETTINGS.get("smoke_test", False))
warmup_iters = int(SETTINGS.get("benchmark_warmup_iters", 3 if smoke else 20))
max_measure = int(SETTINGS.get("benchmark_measure_images", 4 if smoke else 200))
num_measure = min(max_measure, len(bench_dataset))
eval_score_thresh = (
    CONFIG.evaluation.score_thresh
    if CONFIG.evaluation.score_thresh is not None
    else CONFIG.model.score_thresh
)

# Model size: parameters, checkpoint file size, and forward-pass GFLOPs on 1 real image.
params_info = count_parameters(model)
weights_size_mb = round(chosen_weights.stat().st_size / (1024 * 1024), 2)
first_img, _ = bench_dataset[0]
input_hw = [int(first_img.shape[-2]), int(first_img.shape[-1])]
sample_gpu = first_img.to(device)
gflops = measure_gflops(model, sample_gpu, score_thresh=eval_score_thresh)

prev_cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
latencies_ms = []
try:
    if device.type == "cuda":
        # Match benchmark_models_kaggle.ipynb (cudnn.benchmark=on, BS=1, FP32).
        torch.backends.cudnn.benchmark = True
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for _ in range(warmup_iters):
            model.predict([sample_gpu], score_thresh=eval_score_thresh)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        step = max(1, len(bench_dataset) // max(1, num_measure))
        indices = [min(i * step, len(bench_dataset) - 1) for i in range(num_measure)]
        for idx in indices:
            img_t, _ = bench_dataset[idx]
            img_dev = img_t.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            model.predict([img_dev], score_thresh=eval_score_thresh)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((perf_counter() - t0) * 1000.0)

    peak_vram_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else None
    )
    peak_vram_res_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else None
    )
    hw_info = hardware_info(device)
finally:
    torch.backends.cudnn.benchmark = prev_cudnn_benchmark

speed = latency_stats(latencies_ms)
eff_report = {
    "experiment_id": CONFIG.experiment_id,
    "architecture": CONFIG.model.architecture,
    "variant": CONFIG.model.variant,
    "dataset": DATASET_NAME,
    "split": bench_split,
    "weights": chosen_weights.name,
    "batch_size": 1,
    "precision": "fp32",
    "score_thresh": eval_score_thresh,
    "input_hw": input_hw,
    "total_params": params_info["total_params"],
    "total_params_m": round(params_info["total_params"] / 1e6, 2),
    "trainable_params": params_info["trainable_params"],
    "weights_size_mb": weights_size_mb,
    "gflops": gflops,
    "peak_vram_allocated_mb": peak_vram_alloc_mb,
    "peak_vram_reserved_mb": peak_vram_res_mb,
    **speed,
    "hardware": hw_info,
}

eff_path = OUTPUT_DIR / "efficiency_benchmark.json"
eff_path.write_text(json.dumps(eff_report, indent=2) + "\n", encoding="utf-8")

print(f"\n=== Efficiency & Model Size Benchmark (split={bench_split}, BS=1, FP32, predict only) ===")
print(f"  Model          : {CONFIG.model.architecture} ({CONFIG.model.variant}) | input={input_hw[1]}x{input_hw[0]}")
print(f"  Params         : {eff_report['total_params_m']:.2f} M ({eff_report['total_params']:,} params)")
print(f"  Weights size   : {weights_size_mb:.2f} MB ({chosen_weights.name})")
print(f"  GFLOPs / img   : {gflops if gflops is not None else 'N/A'}")
print(
    f"  Latency (ms)   : mean={speed['latency_mean_ms']:.2f} ± {speed['latency_std_ms']:.2f} | "
    f"p50={speed['latency_p50_ms']:.2f} | p95={speed['latency_p95_ms']:.2f} | p99={speed['latency_p99_ms']:.2f}"
)
print(f"  Throughput     : {speed['fps_mean']:.2f} FPS (mean) | {speed['fps_p50']:.2f} FPS (p50) [{num_measure} imgs]")
if peak_vram_alloc_mb is not None:
    print(f"  Peak VRAM      : {peak_vram_alloc_mb:.1f} MB allocated | {peak_vram_res_mb:.1f} MB reserved")
print(f"  Saved JSON     : {eff_path}")

del predictor, model, loaders, sample_gpu
release_cuda_memory()
'''


def collect_sources(project_root: Path) -> dict[str, dict]:
    """Collect all Python packages and modules under src/ deterministically."""
    root = Path(project_root)
    src_root = root / "src"
    sources: dict[str, dict] = {}

    def add(name: str, path: Path | None, is_package: bool) -> None:
        source = path.read_text(encoding="utf-8") if path is not None else ""
        sources[name] = {
            "path": path.relative_to(root).as_posix() if path is not None else None,
            "is_package": is_package,
            "source": source,
            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        }

    py_files = sorted(
        path for path in src_root.rglob("*.py") if "__pycache__" not in path.parts
    )
    directories = sorted(
        {
            parent
            for path in py_files
            for parent in (path.parent, *path.parent.parents)
            if parent == src_root or src_root in parent.parents
        }
    )
    for directory in directories:
        name = ".".join(directory.relative_to(root).parts)
        init = directory / "__init__.py"
        add(name, init if init.is_file() else None, True)

    for path in py_files:
        if path.name != "__init__.py":
            add(".".join(path.relative_to(root).with_suffix("").parts), path, False)

    return dict(sorted(sources.items()))


def collect_configs(project_root: Path, spec: NotebookSpec) -> dict[str, str]:
    """Read the model's canonical YAML/JSON config files needed at runtime."""
    root = Path(project_root)
    return {
        rel_path: (root / rel_path).read_text(encoding="utf-8")
        for rel_path in spec.config_assets
    }


def _specialize(source: str, spec: NotebookSpec) -> str:
    """Point shared cell templates at the model's config files and display name."""
    return (
        source.replace("__UA_DETRAC_CONFIG__", spec.ua_detrac_config)
        .replace("__SOICT_CONFIG__", spec.soict_config)
        .replace("__SPLIT_CONFIG__", SPLIT_CONFIG_ASSET)
        .replace("__MODEL_NAME__", spec.display_name)
        .replace("__MODEL_KEY__", spec.model)
    )


def _cell(source: str, role: str, *, name: str = "", markdown: bool = False) -> dict:
    # Keep embedded Python module bodies byte-for-byte identical to canonical files.
    if role != "source":
        source = textwrap.dedent(source).lstrip("\n")
    cell: dict = {
        "cell_type": "markdown" if markdown else "code",
        "id": hashlib.sha256((role + ":" + name).encode("utf-8")).hexdigest()[:12],
        "metadata": {"vd_role": role},
        "source": source.splitlines(keepends=True),
    }
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    return cell


def _intro_markdown(spec: NotebookSpec) -> str:
    defaults = build_default_settings(spec)
    if spec.model == "yolo26m":
        backbone_note = (
            "bật **Internet** (để tự cài `ultralytics` cho MuSGD, cài `pycocotools` nếu thiếu và tự tải "
            "backbone COCO `yolo26m.pt` có kiểm tra SHA-256; nếu chạy offline thì attach sẵn `yolo26m.pt` "
            "và `ultralytics-8.4.231-py3-none-any.whl`)."
        )
        train_note = (
            "**Huấn luyện theo iteration (`global_step`):** dùng `MuSGD` + `ProgLoss` (O2M→O2O) + suy luận "
            "one-to-one không NMS; fine-tune backbone COCO lớp `0–10` (neck & hai head khởi tạo ngẫu nhiên). "
            "Mặc định `15,000` iters trên UA-DETRAC và `24,000` iters trên SOICT (đổi được trong `SETTINGS`)."
        )
    else:
        backbone_note = (
            "bật **Internet** (để tải ImageNet V1 cho backbone ResNet50 tự viết và cài `pycocotools` nếu thiếu)."
        )
        if defaults["max_iterations"] is None:
            schedule_note = (
                "số iteration, chu kỳ val/checkpoint và warmup lấy theo YAML của dataset đang chọn "
                "(đổi được trong `SETTINGS`)"
            )
        else:
            max_iters = int(defaults["max_iterations"])
            approx_epochs = max_iters * EPOCHS_PER_ITERATION
            schedule_note = (
                f"mặc định `{max_iters:,}` iterations "
                f"(≈ {approx_epochs:.1f} epochs trên UA-DETRAC ở `train_stride=10`, `train_batch_size=4`)"
            )
        train_note = (
            f"**Huấn luyện theo iteration (`global_step`):** {schedule_note}, "
            "khởi tạo backbone ResNet50 tự viết bằng ImageNet V1 (`pretrained_backbone=True`, không dùng detector dựng sẵn)."
        )
    improvement_line = (
        f"\n    - **Cải thiện vật thể nhỏ áp dụng:** {spec.improvement_summary}"
        if spec.improvement_summary
        else ""
    )
    return f"""
    # VehicleDetection — Standalone Kaggle Notebook: {spec.display_name} From Scratch (UA-DETRAC & SOICT)

    Notebook chạy **độc lập hoàn toàn trên Kaggle**, **không cần `git clone`** hay file `.py`/`.zip` code ngoài:
    toàn bộ code `src/` và cấu hình `configs/` của dự án được nhúng trực tiếp thành các cell Python
    đọc được / sửa được và nạp vào bộ nhớ khi chạy **Run All**.

    ### Cách chạy trên Kaggle
    1. Add dataset vào **Input**:
       - **UA-DETRAC:** `bratjay/ua-detrac-orig` (`SETTINGS["dataset"] = "ua_detrac"`).
       - **SOICT (gốc hoặc `SOICT_HACKATHON_DATA_ver2`):** chỉ cần đặt `SETTINGS["dataset"] = "soict"` (để `soict_data_root = None` để tự nhận diện nếu chỉ gắn 1 dataset SOICT, hoặc điền thẳng đường dẫn nếu gắn nhiều bản SOICT).
    2. Chọn **Accelerator → GPU** (T4 / P100) và {backbone_note}
    3. Chạy **Run All** (khuyên đặt `SETTINGS["smoke_test"] = True` cho lần thử đầu 10 iterations trước khi train dài).

    ### Luồng huấn luyện & đánh giá
    - {train_note}{improvement_line}
    - **Stride tự động theo dataset:** để `train_stride / val_stride / test_stride = None` thì UA-DETRAC tự dùng `10 / 10 / 10` (đổi `test_stride = 1` cho đánh giá holdout 56,167 ảnh cuối cùng) và SOICT tự dùng **`1 / 1 / 1`** (không bao giờ bị lấy thiếu ảnh).
    - **Eval trong quá trình train:** tự động chạy `DetectionEvaluator` (COCOeval + lọc ignore D6 cho UA-DETRAC + subgroups kích thước/che khuất D4–D5).
    - **Lưu trọng số tự động** trong `<output_dir>/checkpoints/`:
      - `best_weights.pth` — trọng số tốt nhất theo `val mAP@[0.50:0.95]`
      - `final_weights.pth` — trọng số cuối cùng (**last weights**)
      - `last_checkpoint.pth` — checkpoint đầy đủ (model + optimizer + scheduler + AMP scaler + sampler + early stopping + RNG) để **resume** giữa các phiên Kaggle 12h.
    - **Eval cuối quá trình train:** đánh giá độc lập cả `best_weights.pth` và `final_weights.pth` trên `val`, sau đó đánh giá `best_weights.pth` trên `test`.
    """


def _settings_intro_markdown(spec: NotebookSpec) -> str:
    defaults = build_default_settings(spec)
    if spec.has_backbone_freeze_controls:
        backbone_bullets = (
            "- `pretrained_backbone`: mặc định `True` (nạp ImageNet V1 cho backbone ResNet50 tự viết; đặt `False` để train từ khởi tạo ngẫu nhiên).\n"
            "- `trainable_backbone_layers`: mặc định `3` (đóng băng `conv1`, `bn1`, `layer1`; chỉ train `layer2`, `layer3`, `layer4`).\n"
            "- `freeze_backbone_bn`: mặc định `True` (đóng băng `BatchNorm2d` trong ResNet50 để ổn định ở `batch_size=4`)."
        )
        if defaults["max_iterations"] is None:
            schedule_note = (
                "- `max_iterations` / `validation_interval` / `checkpoint_interval` / `warmup_iters`: "
                "để `None` sẽ lấy theo YAML của dataset đang chọn; điền số nguyên nếu muốn ghi đè "
                f"(`optimizer='{defaults['optimizer']}'`, `lr={defaults['lr']}`)."
            )
        else:
            max_iters = int(defaults["max_iterations"])
            val_interval = int(defaults["validation_interval"])
            ckpt_interval = int(defaults["checkpoint_interval"])
            schedule_note = (
                f"- `max_iterations` / `validation_interval` / `checkpoint_interval`: "
                f"mặc định `{max_iters:,} / {val_interval:,} / {ckpt_interval:,}` "
                f"(`optimizer='{defaults['optimizer']}'`, `lr={defaults['lr']}`)."
            )
    else:
        backbone_bullets = (
            "- `pretrained_backbone`: mặc định `True` (nạp lớp `0–10` từ `yolo26m.pt` chính thức có kiểm tra SHA-256; đặt `False` để train từ đầu).\n"
            "- `backbone_weights`: để `None` sẽ tự tìm `yolo26m.pt` trong `/kaggle/input` hoặc tự tải vào `/tmp/vd_weights/yolo26m.pt` (khi resume không cần file này).\n"
            "- `optimizer`: mặc định `'musgd'` (dùng `MuSGD` với LR ×3 cho classification towers)."
        )
        schedule_note = (
            "- `max_iterations` / `validation_interval` / `checkpoint_interval` / `early_stopping_patience`: "
            "để `None` sẽ lấy đúng preset của dataset (`ua_detrac`: `15,000 / 1,500 / 1,500 / 5`; `soict`: `24,000 / 2,000 / 2,000 / 10`); điền số nguyên nếu muốn ghi đè."
        )
    return f"""
    ## Cấu hình thí nghiệm (`SETTINGS`)
    Chỉnh mọi tham số tại đây trước khi chạy:
    - `dataset`: chọn `"ua_detrac"` hoặc `"soict"` (SOICT gốc hoặc `SOICT_HACKATHON_DATA_ver2`).
    - `data_root`: đường dẫn dataset UA-DETRAC trên Kaggle (mặc định `/kaggle/input/datasets/bratjay/ua-detrac-orig`).
    - `soict_data_root`: để `None` sẽ tự tìm dataset SOICT duy nhất trong `/kaggle/input` (báo lỗi nếu gắn từ 2 bộ SOICT trở lên để tránh nhầm v1 và v2); có thể điền thẳng đường dẫn (vd `/kaggle/input/datasets/<user>/soict-hackathon-data-ver2`).
    - `output_dir` / `run_name`: để `None` sẽ tự đặt theo tên dataset đang chọn (vd `/kaggle/working/outputs/{spec.soict_experiment_id}` khi chọn `soict`); ghi chuỗi riêng nếu muốn tách thư mục (vd `..._v2`).
    - `train_stride` / `val_stride` / `test_stride`: để `None` sẽ tự chọn chuẩn theo dataset (`ua_detrac`: `10 / 10 / 10`, `soict`: **`1 / 1 / 1`**).
    - `smoke_test`: đổi thành `True` để chạy thử nhanh 10 iterations (eval tại iter 5 & 10) kiểm tra luồng trước khi train dài.
    - `num_workers`: giữ `0` để tương thích với module nhúng trong bộ nhớ và bảo đảm resume RNG chính xác.
    {schedule_note}
    {backbone_bullets}
    - `augment_enabled`: mặc định bật `RandomHorizontalFlip (0.5)` và `ColorJitter (brightness/contrast/saturation=0.2, p=0.8)` chỉ áp dụng trên tập `train`.
    - `resume`: truyền đường dẫn `last_checkpoint.pth` từ phiên Kaggle trước nếu muốn train nối tiếp.
    - `run_test_eval`: mặc định `True` (tự động eval `best_weights.pth` trên tập `test` sau khi xong `val`; đặt `False` nếu chỉ muốn eval `val`).
    """


def build_notebook(
    project_root: str | Path,
    output_path: str | Path | None = None,
    model: str = "fcos",
) -> dict:
    """Build one model's standalone Kaggle notebook dict and optionally write it to disk."""
    spec = ALL_NOTEBOOK_SPECS[model]
    root = Path(project_root)
    sources = collect_sources(root)
    configs = collect_configs(root, spec)
    manifest = {
        name: {key: value for key, value in item.items() if key != "source"}
        for name, item in sources.items()
    }
    config_hashes = {
        rel: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for rel, text in configs.items()
    }

    dep_source = YOLO_DEPENDENCY_SOURCE if spec.requires_ultralytics else DEPENDENCY_SOURCE
    cells = [
        _cell(_intro_markdown(spec), "intro", markdown=True),
        _cell(dep_source, "dependencies"),
        _cell(
            """
            ## Embedded canonical codebase (`src/` + `configs/`)
            Mỗi cell `%%vd_module <name>` bên dưới chứa nguyên văn code Python của dự án
            (được kiểm tra SHA256 khớp file gốc trên repo). Khi dùng **Run All**, toàn bộ
            module sẽ được nạp vào bộ nhớ mà không cần `git clone`.
            """,
            "source_intro",
            markdown=True,
        ),
        _cell(
            "EXPECTED_SOURCE_MANIFEST = "
            + pprint.pformat(manifest, sort_dicts=False, width=100)
            + "\n\n"
            + textwrap.dedent(MODULE_SETUP_SOURCE).lstrip("\n"),
            "module_setup",
        ),
    ]

    for name, item in sources.items():
        if item["path"] is None:
            continue
        cell = _cell(f"%%vd_module {name}\n" + item["source"], "source", name=name)
        cell["metadata"]["vd_module"] = name
        cells.append(cell)

    cells.extend(
        [
            _cell(
                "EMBEDDED_CONFIGS = " + pprint.pformat(configs, sort_dicts=False, width=100) + "\n",
                "configs",
            ),
            _cell(LOADER_SOURCE, "loader"),
            _cell(_settings_intro_markdown(spec), "settings_intro", markdown=True),
            _cell(
                "SETTINGS = "
                + pprint.pformat(build_default_settings(spec), sort_dicts=False, width=95)
                + "\n",
                "settings",
            ),
            _cell("## Preflight: kiểm tra dataset, DataLoader & ảnh mẫu", "preflight_intro", markdown=True),
            _cell(PREFLIGHT_SOURCE, "preflight"),
            _cell(
                """
                ## Huấn luyện __MODEL_NAME__ (Eval định kỳ + lưu `best_weights.pth`, `final_weights.pth`, `last_checkpoint.pth`)
                Gọi trực tiếp `src.cli.train.main(...)` trên cấu hình đã giải quyết.
                """,
                "train_intro",
                markdown=True,
            ),
            _cell(TRAIN_SOURCE, "train"),
            _cell("## Biểu đồ huấn luyện & lịch sử validation theo iteration", "curves_intro", markdown=True),
            _cell(CURVES_SOURCE, "curves"),
            _cell(
                """
                ## Đánh giá cuối quá trình train (`best_weights.pth` vs `final_weights.pth`)
                Chạy `src.cli.evaluate.main(...)` (COCOeval + ignore D6 cho UA-DETRAC + subgroups D4–D5) trên tập `val`
                cho cả best weight và last weight, và tùy chọn chạy tập `test`.
                """,
                "eval_intro",
                markdown=True,
            ),
            _cell(EVAL_SOURCE, "eval"),
            _cell(
                """
                ## Đo tốc độ suy luận (Latency / FPS) & độ nặng mô hình (Params, GFLOPs, Weights MB, Peak VRAM)
                Đo chuẩn batch size 1, FP32 trên ảnh thật bằng đúng các hàm của `src.evaluation.model_benchmark`
                (đồng bộ CUDA, loại trừ thời gian đọc ảnh từ đĩa) và lưu vào `efficiency_benchmark.json`.
                """,
                "benchmark_intro",
                markdown=True,
            ),
            _cell(BENCHMARK_SOURCE, "benchmark"),
            _cell("## Inference trực quan mẫu ảnh `val` bằng `best_weights.pth`", "infer_intro", markdown=True),
            _cell(INFER_SOURCE, "infer"),
            _cell("## Kiểm kê toàn bộ artifacts trong `/kaggle/working`", "artifacts_intro", markdown=True),
            _cell(ARTIFACTS_SOURCE, "artifacts"),
        ]
    )

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "vd_source_manifest": manifest,
            "vd_config_sha256": config_hashes,
        },
        "cells": [
            dict(cell, source=_specialize("".join(cell["source"]), spec).splitlines(keepends=True))
            if cell["metadata"]["vd_role"] != "source"
            else cell
            for cell in cells
        ],
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return notebook


def main(argv: list[str] | None = None, default_model: str = "all") -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(*ALL_NOTEBOOK_SPECS, "original", "improved", "all"),
        default=default_model,
        help="Detector notebook group or spec to build (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for a single model.",
    )
    args = parser.parse_args(argv)
    if args.model == "all":
        models = tuple(ALL_NOTEBOOK_SPECS)
    elif args.model == "original":
        models = tuple(NOTEBOOK_SPECS)
    elif args.model == "improved":
        models = tuple(IMPROVED_NOTEBOOK_SPECS)
    else:
        models = (args.model,)
    if args.output is not None and len(models) != 1:
        parser.error("--output requires a single --model")
    for model in models:
        output = args.output or root / "notebooks" / ALL_NOTEBOOK_SPECS[model].notebook_name
        notebook = build_notebook(root, output, model=model)
        print(
            f"Wrote {output} ({len(notebook['cells'])} cells, "
            f"{len(notebook['metadata']['vd_source_manifest'])} embedded modules)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
