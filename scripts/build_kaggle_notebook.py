"""Build a standalone Kaggle training notebook for one local detector.

Usage:
    uv run python scripts/build_kaggle_notebook.py --model fcos
    uv run python scripts/build_kaggle_notebook.py --model retinanet
    uv run python scripts/build_kaggle_notebook.py --model faster_rcnn_ua_detrac
    uv run python scripts/build_kaggle_notebook.py --model faster_rcnn_soict
    uv run python scripts/build_kaggle_notebook.py --model all

Each generated notebook embeds all runtime `src/` Python modules and the model's
UA-DETRAC/SOICT config files directly as visible, editable cells loaded in memory via a custom
`MetaPathFinder`. On Kaggle, no `git clone`, private repo credentials, or external
`.py` files are needed — attach UA-DETRAC, select GPU, and click Run All.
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
    """Model-specific names, configs and Kaggle output locations for one notebook."""

    model: str
    display_name: str
    ua_detrac_config: str
    soict_config: str
    experiment_id: str
    notebook_name: str
    dataset: str = "ua_detrac"
    run_name: str | None = None
    max_iterations: int = 15000
    validation_interval: int = 1500
    train_stride: int = 10
    test_stride: int = 10
    warmup_iters: int = 500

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
        notebook_name="train_fcos_kaggle.ipynb",
    ),
    "retinanet": NotebookSpec(
        model="retinanet",
        display_name="RetinaNet",
        ua_detrac_config="configs/experiments/retinanet_r50_fpn.yaml",
        soict_config="configs/experiments/retinanet_r50_fpn_soict.yaml",
        experiment_id="exp05_retinanet_r50_fpn",
        notebook_name="train_retinanet_kaggle.ipynb",
    ),
    "faster_rcnn_ua_detrac": NotebookSpec(
        model="faster_rcnn",
        display_name="Faster R-CNN",
        ua_detrac_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml",
        soict_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml",
        experiment_id="faster_rcnn_r50_fpn_imagenet_ua_detrac",
        notebook_name="train_faster_rcnn_ua_detrac_kaggle.ipynb",
        run_name="faster_rcnn_r50_fpn_imagenet_ua_detrac_kaggle",
        max_iterations=36000,
        validation_interval=3000,
        train_stride=5,
        warmup_iters=1000,
    ),
    "faster_rcnn_soict": NotebookSpec(
        model="faster_rcnn",
        display_name="Faster R-CNN",
        ua_detrac_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml",
        soict_config="configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml",
        experiment_id="faster_rcnn_r50_fpn_imagenet_soict",
        notebook_name="train_faster_rcnn_soict_kaggle.ipynb",
        dataset="soict",
        run_name="faster_rcnn_r50_fpn_imagenet_soict_kaggle",
        max_iterations=24000,
        validation_interval=2000,
        train_stride=1,
        test_stride=1,
    ),
}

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
    """Default Kaggle run settings shared by every local detector notebook."""
    return {
        "dataset": spec.dataset,
        "data_root": "/kaggle/input/datasets/bratjay/ua-detrac-orig",
        "soict_data_root": "/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco",
        "output_dir": f"/kaggle/working/outputs/{spec.experiment_id}",
        "run_name": spec.run_name or f"{spec.experiment_id.split('_', 1)[1]}_kaggle",
        "smoke_test": False,
        "resume": None,
        "device": "auto",
        "seed": 42,
        "max_iterations": spec.max_iterations,
        "validation_interval": spec.validation_interval,
        "checkpoint_interval": spec.validation_interval,
        "log_interval": 50,
        "timing_iters": 50,
        # Dataset & DataLoader (num_workers=0 required for in-memory embedded modules)
        "train_stride": spec.train_stride,
        "val_stride": 10 if spec.dataset == "ua_detrac" else 1,
        "test_stride": spec.test_stride,
        "mask_ignored_on_train": spec.dataset == "ua_detrac",
        "train_batch_size": 4,
        "eval_batch_size": 4,
        "num_workers": 0,
        # Model & optimization
        "pretrained_backbone": True,
        "trainable_backbone_layers": 3,
        "freeze_backbone_bn": True,
        "lr": 0.005,
        "warmup_iters": spec.warmup_iters,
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
        "infer_score_thresh": 0.30,
        "num_visual_samples": 4,
    }



PREFLIGHT_SOURCE = r'''
import json
from pathlib import Path

from IPython.display import Image as IPyImage
from IPython.display import display
from PIL import Image, ImageDraw
import torch

from src.config import load_experiment_config
from src.data import build_dataloaders, resolve_soict_root


def is_valid_ua_detrac_root(candidate: Path) -> bool:
    return (
        (candidate / "DETRAC-Images" / "DETRAC-Images").is_dir()
        and (candidate / "DETRAC-Train-Annotations-XML" / "DETRAC-Train-Annotations-XML").is_dir()
        and (candidate / "DETRAC-Test-Annotations-XML" / "DETRAC-Test-Annotations-XML").is_dir()
    )


def resolve_ua_detrac_root(configured_root, search_base: Path = Path("/kaggle/input")) -> Path:
    if configured_root is not None:
        candidate = Path(configured_root)
        if is_valid_ua_detrac_root(candidate):
            return candidate
        raise FileNotFoundError(
            f"Invalid UA-DETRAC root: {candidate}. Expected doubled Kaggle folders "
            "(DETRAC-Images/DETRAC-Images, DETRAC-Train-Annotations-XML/..., DETRAC-Test-Annotations-XML/...)."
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
            if depth >= 3:
                continue
            for child in sorted(current.iterdir()):
                if child.is_dir() and child.name != "DETRAC-Images":
                    queue.append((child, depth + 1))
    raise FileNotFoundError(
        "Could not locate UA-DETRAC under /kaggle/input. Attach dataset 'bratjay/ua-detrac-orig' "
        "or set SETTINGS['data_root'] explicitly."
    )


DEFAULT_UA_DETRAC_ROOT = "/kaggle/input/datasets/bratjay/ua-detrac-orig"
DEFAULT_SOICT_ROOT = "/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco"


def resolve_kaggle_soict_root(configured_root, search_base: Path = Path("/kaggle/input")) -> Path:
    if configured_root is not None:
        return resolve_soict_root(configured_root)
    for candidate in (
        search_base / "datasets" / "phamduccuong05" / "soict-hackathon-coco",
        search_base / "soict-hackathon-coco",
        search_base,
    ):
        try:
            return resolve_soict_root(candidate)
        except FileNotFoundError:
            pass
    if search_base.is_dir():
        queue = [(search_base, 0)]
        while queue:
            current, depth = queue.pop(0)
            try:
                return resolve_soict_root(current)
            except FileNotFoundError:
                pass
            if depth >= 3:
                continue
            for child in sorted(current.iterdir()):
                if child.is_dir():
                    queue.append((child, depth + 1))
    raise FileNotFoundError(
        "Could not locate SOICT COCO dataset under /kaggle/input. Attach dataset "
        "'phamduccuong05/soict-hackathon-coco' or set SETTINGS['soict_data_root'] explicitly."
    )


def fmt_override(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    return str(value)


def build_overrides(
    settings: dict,
    dataset_name: str,
    dataset_root: Path,
    split_config: Path | None,
) -> list[str]:
    smoke = bool(settings.get("smoke_test", False))
    max_iters = 10 if smoke else int(settings["max_iterations"])
    val_interval = 5 if smoke else int(settings["validation_interval"])
    ckpt_interval = 5 if smoke else int(settings["checkpoint_interval"])
    log_interval = 2 if smoke else int(settings["log_interval"])
    timing_iters = 5 if smoke else int(settings["timing_iters"])
    warmup_iters = 2 if smoke else int(settings["warmup_iters"])
    patience = 0 if smoke else int(settings["early_stopping_patience"])
    run_name = (
        f"{settings['run_name']}_smoke" if smoke else str(settings["run_name"])
    )
    out_dir = Path(settings["output_dir"])
    if smoke:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
    overrides = [
        f"run_name={fmt_override(run_name)}",
        f"seed={int(settings['seed'])}",
        f"device={fmt_override(str(settings['device']))}",
        f"output_dir={fmt_override(out_dir.as_posix())}",
        f"data.dataset={fmt_override(dataset_name)}",
        f"data.root={fmt_override(dataset_root.as_posix())}",
        f"data.train_stride={int(settings['train_stride'])}",
        f"data.val_stride={int(settings['val_stride'])}",
        f"data.test_stride={int(settings['test_stride'])}",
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
        f"model.trainable_backbone_layers={fmt_override(settings['trainable_backbone_layers'])}",
        f"model.extra.freeze_backbone_bn={fmt_override(bool(settings.get('freeze_backbone_bn', False)))}",
        f"training.max_iterations={max_iters}",
        f"training.validation_interval={val_interval}",
        f"training.amp_enabled={fmt_override(bool(settings['amp_enabled']))}",
        f"training.optimizer.lr={float(settings['lr'])}",
        f"training.scheduler.warmup_iters={warmup_iters}",
        f"training.early_stopping.patience={patience}",
        f"training.checkpoint.interval={ckpt_interval}",
        "training.checkpoint.save_best=true",
        "training.checkpoint.save_final=true",
        f"training.logging.log_interval={log_interval}",
        f"training.logging.timing_iters={timing_iters}",
    ]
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
    configured_soict = SETTINGS.get("data_root")
    if configured_soict == DEFAULT_UA_DETRAC_ROOT:
        configured_soict = SETTINGS.get("soict_data_root", DEFAULT_SOICT_ROOT)
    DATASET_ROOT = resolve_kaggle_soict_root(configured_soict)
    ACTIVE_SPLIT_CONFIG = None
else:
    raise ValueError(f"Unsupported SETTINGS['dataset']={DATASET_NAME!r}; use 'ua_detrac' or 'soict'.")

COMMON_OVERRIDES = build_overrides(SETTINGS, DATASET_NAME, DATASET_ROOT, ACTIVE_SPLIT_CONFIG)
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

    print(f"DATASET       : {DATASET_NAME} @ {DATASET_ROOT}")
    print(f"CLASSES       : {list(CONFIG.model.class_names)}")
    print(f"OUTPUT_DIR    : {OUTPUT_DIR}")
    print(f"Device / AMP  : {CONFIG.resolve_device()} / amp={CONFIG.training.amp_enabled}")
    print(
        f"Schedule      : max_iterations={CONFIG.training.max_iterations:,} (≈ {approx_epochs:.2f} epochs), "
        f"val_interval={CONFIG.training.validation_interval:,}, "
        f"ckpt_interval={CONFIG.training.checkpoint.interval:,}"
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
    print(f"\n========== Evaluating {chosen.name} on official test split ==========")
    test_results = run_eval(chosen, "test", test_json)
    print(test_json.with_suffix(".report.txt").read_text(encoding="utf-8"))
else:
    print("\nOfficial test split evaluation skipped (set SETTINGS['run_test_eval'] = True when finalized).")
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


def build_notebook(
    project_root: str | Path,
    output_path: str | Path | None = None,
    model: str = "fcos",
) -> dict:
    """Build one model's standalone Kaggle notebook dict and optionally write it to disk."""
    spec = NOTEBOOK_SPECS[model]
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

    cells = [
        _cell(
            """
            # VehicleDetection — Standalone Kaggle Notebook: __MODEL_NAME__ From Scratch (UA-DETRAC)

            Notebook chạy **độc lập hoàn toàn trên Kaggle**, **không cần `git clone`** hay file `.py` ngoài:
            toàn bộ code `src/` và cấu hình `configs/` của dự án được nhúng trực tiếp thành các cell Python
            đọc được / sửa được và nạp vào bộ nhớ khi chạy **Run All**.

            ### Cách chạy trên Kaggle
            1. Add dataset **UA-DETRAC** (`bratjay/ua-detrac-orig`) vào **Input** (mặc định `SETTINGS["data_root"] = "/kaggle/input/datasets/bratjay/ua-detrac-orig"`).
            2. Chọn **Accelerator → GPU** (T4 / P100) và bật **Internet** (để tải ImageNet V1 cho backbone ResNet50 tự viết và cài `pycocotools` nếu thiếu).
            3. Chạy **Run All** (khuyên đặt `SETTINGS["smoke_test"] = True` cho lần thử đầu 10 iterations trước khi chạy full `15,000` iterations).

            ### Luồng huấn luyện & đánh giá
            - **Huấn luyện theo iteration (`global_step`):** mặc định `15,000` iterations (≈ 8.9 epochs ở `train_stride=10`, `train_batch_size=4`), khởi tạo backbone ResNet50 tự viết bằng ImageNet V1 (`pretrained_backbone=True`, không dùng detector dựng sẵn).
            - **Eval trong quá trình train:** tự động chạy `DetectionEvaluator` (COCOeval + lọc ignore D6 + subgroups kích thước/che khuất D4–D5, có log tiến độ theo batch) mỗi `1,500` iterations và tại iteration cuối.
            - **Lưu trọng số tự động** trong `<output_dir>/checkpoints/`:
              - `best_weights.pth` — trọng số tốt nhất theo `val mAP@[0.50:0.95]`
              - `final_weights.pth` — trọng số cuối cùng (**last weights**)
              - `last_checkpoint.pth` — checkpoint đầy đủ (model + optimizer + scheduler + AMP scaler + sampler + early stopping + RNG) để **resume** giữa các phiên Kaggle 12h.
            - **Eval cuối quá trình train:** đánh giá độc lập cả `best_weights.pth` và `final_weights.pth` trên `val` (so sánh trực tiếp), sau đó đánh giá `best_weights.pth` trên **đủ 40 video `test` (cả 4 thời tiết) với `test_stride=10`** (~5,634 ảnh; có thể đổi `test_stride=1` cho đánh giá holdout 56,167 ảnh cuối cùng của paper).
            """,
            "intro",
            markdown=True,
        ),
        _cell(DEPENDENCY_SOURCE, "dependencies"),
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
            _cell(
                """
                ## Cấu hình thí nghiệm (`SETTINGS`)
                Chỉnh mọi tham số tại đây trước khi chạy:
                - `dataset`: chọn `"ua_detrac"` hoặc `"soict"` (SOICT Hackathon 2024 Roboflow COCO).
                - `data_root`: đường dẫn dataset UA-DETRAC trên Kaggle (mặc định `/kaggle/input/datasets/bratjay/ua-detrac-orig`).
                - `soict_data_root`: đường dẫn dataset SOICT trên Kaggle (mặc định `/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco`; khi đổi `dataset` sang `"soict"`, notebook tự dùng đường dẫn này và bạn nhớ đổi `train_stride`/`val_stride`/`test_stride` thành `1`).
                - `smoke_test`: đổi thành `True` để chạy thử nhanh 10 iterations (eval tại iter 5 & 10) kiểm tra luồng trước khi train dài `15,000` iterations.
                - `num_workers`: giữ `0` để tương thích với module nhúng trong bộ nhớ và bảo đảm resume RNG chính xác.
                - `pretrained_backbone`: mặc định `True` (nạp ImageNet V1 cho backbone ResNet50 tự viết; đặt `False` nếu muốn train backbone từ khởi tạo ngẫu nhiên).
                - `trainable_backbone_layers`: mặc định `3` (đóng băng `conv1`, `bn1`, `layer1`; chỉ train `layer2`, `layer3`, `layer4`).
                - `freeze_backbone_bn`: mặc định `True` (đóng băng toàn bộ `BatchNorm2d` trong ResNet50 — cả weight/bias lẫn running mean/var — để ổn định khi train với `batch_size=4`).
                - `augment_enabled`: mặc định bật `RandomHorizontalFlip (0.5)` và `ColorJitter (brightness/contrast/saturation=0.2, p=0.8)` chỉ áp dụng trên tập `train`.
                - `resume`: truyền đường dẫn `last_checkpoint.pth` từ phiên Kaggle trước nếu muốn train nối tiếp.
                - `test_stride`: mặc định `10` (đủ 40 video test & 4 thời tiết ≈ 5,634 ảnh); đổi thành `1` khi chạy đánh giá holdout 56,167 ảnh cuối cùng cho paper.
                - `run_test_eval`: mặc định `True` (tự động eval `best_weights.pth` trên 40 video test ở `test_stride=10` sau khi xong `val`; đặt `False` nếu chỉ muốn eval `val`).
                """,
                "settings_intro",
                markdown=True,
            ),
            _cell(
                "SETTINGS = "
                + pprint.pformat(build_default_settings(spec), sort_dicts=False, width=95)
                + "\n",
                "settings",
            ),
            _cell("## Preflight: kiểm tra dataset, DataLoader & ảnh mẫu sau masking D7", "preflight_intro", markdown=True),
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
                Chạy `src.cli.evaluate.main(...)` (COCOeval + ignore D6 + subgroups D4–D5) trên tập `val`
                cho cả best weight và last weight, và tùy chọn chạy tập `test` chính thức.
                """,
                "eval_intro",
                markdown=True,
            ),
            _cell(EVAL_SOURCE, "eval"),
            _cell("## Inference trực quan mẫu ảnh `val` bằng `best_weights.pth`", "infer_intro", markdown=True),
            _cell(INFER_SOURCE, "infer"),
            _cell("## Kiểm kê toàn bộ artifacts trong `/kaggle/working`", "artifacts_intro", markdown=True),
            _cell(ARTIFACTS_SOURCE, "artifacts"),
        ]
    )

    if spec.model == "faster_rcnn":
        title, input_ref = (
            ("UA-DETRAC", "bratjay/ua-detrac-orig")
            if spec.dataset == "ua_detrac"
            else ("SOICT", "phamduccuong05/soict-hackathon-coco")
        )
        settings = build_default_settings(spec)
        descriptions = {
            "intro": f"""
                # VehicleDetection — Faster R-CNN tự viết trên {title}

                Gắn dataset **{input_ref}** vào Kaggle Input. Chọn GPU và bật Internet
                để tải checkpoint ImageNet V1 cho backbone ResNet-50.

                Chạy **Save & Run** để train, đối chiếu best và final weights trên
                validation, rồi chấm best weights trên test chính thức.
            """,
            "settings_intro": f"""
                ## Cấu hình thí nghiệm

                Train tối đa **{spec.max_iterations:,}** bước. Validation và lưu
                checkpoint mỗi **{spec.validation_interval:,}** bước.
                Stride train, val, test là **{spec.train_stride}/{settings['val_stride']}/{spec.test_stride}**.

                Fine-tune ba stage cuối của ResNet-50 ImageNet V1. Stem, layer1
                và BatchNorm được freeze. FPN, RPN và RoI head khởi tạo ngẫu nhiên.
                Dùng SETTINGS["resume"] để tiếp tục từ last_checkpoint.pth của cùng recipe.
                Đặt SETTINGS["smoke_test"] = True để chạy thử 10 bước.
            """,
            "preflight_intro": "## Preflight và xem ảnh mẫu train",
        }
        for index, cell in enumerate(cells):
            role = cell["metadata"]["vd_role"]
            if role in descriptions:
                cells[index] = _cell(descriptions[role], role, markdown=True)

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
        choices=(*NOTEBOOK_SPECS, "all"),
        default=default_model,
        help="Detector notebook to build (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for a single model (default: notebooks/train_<model>_kaggle.ipynb).",
    )
    args = parser.parse_args(argv)
    models = tuple(NOTEBOOK_SPECS) if args.model == "all" else (args.model,)
    if args.output is not None and len(models) != 1:
        parser.error("--output requires a single --model")
    for model in models:
        output = args.output or root / "notebooks" / NOTEBOOK_SPECS[model].notebook_name
        notebook = build_notebook(root, output, model=model)
        print(
            f"Wrote {output} ({len(notebook['cells'])} cells, "
            f"{len(notebook['metadata']['vd_source_manifest'])} embedded modules)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
