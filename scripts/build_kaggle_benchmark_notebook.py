"""Build the standalone Kaggle notebook that benchmarks every trained detector.

Usage:
    uv run python scripts/build_kaggle_benchmark_notebook.py

The notebook embeds all runtime `src/` modules (same mechanism as the training notebooks),
finds every training output folder under `/kaggle/input` (`resolved_config.json` +
`checkpoints/best_weights.pth`), and runs `src.cli.compare` on them, one model per GPU at a time (several GPUs split the runs):
mAP@0.5 / mAP@[.5:.95], parameter count, GFLOPs and per-image latency (mean, p50, p95, p99, FPS).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pprint
import sys
import textwrap
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_kaggle_notebook import (  # noqa: E402
    DEPENDENCY_SOURCE,
    LOADER_CORE_SOURCE,
    MODULE_SETUP_SOURCE,
    SPLIT_CONFIG_ASSET,
    _cell,
    collect_sources,
)

NOTEBOOK_NAME = "benchmark_models_kaggle.ipynb"

SETTINGS = {
    # Where the trained runs are uploaded (searched recursively for resolved_config.json).
    "runs_root": "/kaggle/input",
    "weights_names": ["best_weights.pth", "final_weights.pth"],
    "only": [],  # e.g. ["fcos", "soict"] keeps runs whose name contains any of these
    # Dataset roots; None or a wrong path falls back to searching /kaggle/input.
    "ua_detrac_root": "/kaggle/input/datasets/bratjay/ua-detrac-orig",
    "soict_root": "/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco",
    "split": "test",
    "test_stride": {"ua_detrac": 10, "soict": 1},
    # Timing: batch size 1, one model per GPU at a time. "auto" = every visible GPU (Kaggle T4 x2 ->
    # one worker process per GPU, runs split between them); or a list such as ["cuda:0"].
    "devices": "auto",
    "warmup_iters": 20,
    "amp": False,  # False = fp32 (same precision as training-time evaluation)
    "cudnn_benchmark": True,  # cuDNN autotunes conv algorithms; UA-DETRAC images share one size
    "measure_flops": True,
    "max_images": None,  # e.g. 50 for a quick smoke run
    "num_workers": 0,  # keep 0: embedded modules live only in this kernel's memory
    "output_dir": "/kaggle/working/model_benchmark",
    "skip_existing": True,  # reuse finished per-run JSON after a restart
}

RESOLVE_SOURCE = r'''
from pathlib import Path

import torch

from src.data import resolve_soict_root

SEARCH_BASE = Path(SETTINGS["runs_root"])  # datasets and runs both live under /kaggle/input
SKIP_SEARCH = {"DETRAC-Images", "images", "train", "valid", "val", "test", "checkpoints"}


def is_ua_detrac_root(path: Path) -> bool:
    return (
        (path / "DETRAC-Images" / "DETRAC-Images").is_dir()
        and (path / "DETRAC-Train-Annotations-XML" / "DETRAC-Train-Annotations-XML").is_dir()
        and (path / "DETRAC-Test-Annotations-XML" / "DETRAC-Test-Annotations-XML").is_dir()
    )


def is_soict_root(path: Path) -> bool:
    try:
        resolve_soict_root(path)
        return True
    except FileNotFoundError:
        return False


def find_root(configured, check, max_depth: int = 5):
    if configured and check(Path(configured)):
        return Path(configured)
    queue = [(SEARCH_BASE, 0)] if SEARCH_BASE.is_dir() else []
    while queue:
        current, depth = queue.pop(0)
        if check(current):
            return current
        if depth < max_depth:
            queue.extend(
                (child, depth + 1)
                for child in sorted(current.iterdir())
                if child.is_dir() and child.name not in SKIP_SEARCH
            )
    return None


DATA_ROOTS = {}
ua_root = find_root(SETTINGS["ua_detrac_root"], is_ua_detrac_root)
if ua_root is not None:
    DATA_ROOTS["ua_detrac"] = ua_root
soict_root = find_root(SETTINGS["soict_root"], is_soict_root)
if soict_root is not None:
    DATA_ROOTS["soict"] = resolve_soict_root(soict_root)

print("Dataset roots:", {k: str(v) for k, v in DATA_ROOTS.items()} or "none found")
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(f"GPU {index}: {props.name} | {props.total_memory / 2**30:.1f} GiB")
    print("Each GPU benchmarks one model at a time; several GPUs split the runs between worker processes.")
else:
    print("WARNING: no GPU attached; latency numbers will be CPU numbers.")
'''

LIST_SOURCE = r'''
from src.cli.compare import main as compare_main


def resolve_devices(setting) -> list[str]:
    if not torch.cuda.is_available():
        return []
    if setting == "auto":
        return [f"cuda:{index}" for index in range(torch.cuda.device_count())]
    return list(setting)


def build_argv(settings: dict) -> list[str]:
    argv = ["--runs-root", settings["runs_root"], "--split", settings["split"]]
    for name in settings["weights_names"]:
        argv += ["--weights-name", name]
    for token in settings["only"]:
        argv += ["--only", token]
    for dataset, root in DATA_ROOTS.items():
        argv += ["--data-root", f"{dataset}={root}"]
    for dataset, stride in settings["test_stride"].items():
        argv += ["--test-stride", f"{dataset}={int(stride)}"]
    argv += ["--split-config", str(CONFIG_PATHS["__SPLIT_CONFIG__"])]
    argv += ["--warmup-iters", str(int(settings["warmup_iters"]))]
    argv += ["--num-workers", str(int(settings["num_workers"]))]
    argv += ["--output-dir", settings["output_dir"]]
    devices = resolve_devices(settings["devices"])
    if len(devices) > 1:
        argv += ["--devices", ",".join(devices)]
    elif devices:
        argv += ["--device", devices[0]]
    if settings["max_images"]:
        argv += ["--max-images", str(int(settings["max_images"]))]
    if settings["amp"]:
        argv.append("--amp")
    if settings["cudnn_benchmark"]:
        argv.append("--cudnn-benchmark")
    if not settings["measure_flops"]:
        argv.append("--no-flops")
    if settings["skip_existing"]:
        argv.append("--skip-existing")
    return argv


ARGV = build_argv(SETTINGS)
print("compare args:", " ".join(ARGV))
compare_main([*ARGV, "--list"])
'''

RUN_SOURCE = r'''
import gc
import os
import tempfile

# Worker processes (one per GPU) import src from disk: write the embedded modules out once.
VD_SRC_ROOT = Path(tempfile.gettempdir()) / "vd_src"
for module_name, item in EMBEDDED_SOURCES.items():
    target = VD_SRC_ROOT / (item["path"] or module_name.replace(".", "/") + "/__init__.py")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(item["source"], encoding="utf-8")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(VD_SRC_ROOT), os.environ.get("PYTHONPATH")]))

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
exit_code = compare_main(ARGV)
print("All runs succeeded" if exit_code == 0 else "Some runs failed: see status column and runs/*.json")
'''

REPORT_SOURCE = r'''
import json

from IPython.display import Markdown, display

OUTPUT_DIR = Path(SETTINGS["output_dir"])
display(Markdown((OUTPUT_DIR / "summary.md").read_text(encoding="utf-8")))

for result in json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8")):
    if result.get("status") != "ok":
        print(f"{result['name']}: {result['status']} -> {result.get('error')}")

print("\nFiles:")
for path in sorted(OUTPUT_DIR.rglob("*")):
    if path.is_file():
        print(f"  {path.relative_to(OUTPUT_DIR)}  ({path.stat().st_size / 1024:.1f} KB)")
'''


def build_notebook(project_root: str | Path, output_path: str | Path | None = None) -> dict:
    root = Path(project_root)
    sources = collect_sources(root)
    configs = {SPLIT_CONFIG_ASSET: (root / SPLIT_CONFIG_ASSET).read_text(encoding="utf-8")}
    manifest = {
        name: {key: value for key, value in item.items() if key != "source"}
        for name, item in sources.items()
    }

    cells = [
        _cell(
            """
            # VehicleDetection — Benchmark các mô hình đã train (Kaggle)

            Notebook chạy độc lập (code `src/` được nhúng, không cần `git clone`). Với mỗi run đã train,
            đo trên **cùng một split, cùng GPU, batch size 1**:

            | Nhóm | Chỉ số |
            | --- | --- |
            | Độ chính xác | mAP@0.5, mAP@[.5:.95], mAP@0.75, AP_small (+ toàn bộ subgroup trong JSON) |
            | Kích thước | Số tham số, GFLOPs/ảnh (conv/matmul, không tính NMS) |
            | Tốc độ | Thời gian suy luận trung bình mỗi ảnh, p50/p90/p95/p99, FPS |
            | Bộ nhớ | Peak VRAM (allocated/reserved) |

            **Thời gian đo** = `model.predict` (normalize + forward + decode/NMS), ảnh đã nằm trên GPU,
            có `torch.cuda.synchronize`; không tính đọc/giải mã JPEG. Mỗi ảnh được đánh giá cũng là một ảnh được đo giờ
            (warmup chạy trên ảnh đầu tiên trước khi đo).

            **VRAM:** mỗi lần chỉ nạp một mô hình, giải phóng (`del` + `empty_cache`) trước mô hình kế tiếp; lỗi
            out-of-memory của một mô hình được ghi `status=oom` và notebook chạy tiếp các mô hình còn lại.

            ### Cách chạy
            1. **Input:** thêm dataset UA-DETRAC (`bratjay/ua-detrac-orig`) và/hoặc SOICT, cùng các thư mục output đã train
               (mỗi run cần `resolved_config.json` và `checkpoints/best_weights.pth`; zip từ notebook train giải nén là đủ).
               Các run đã có (4 kiến trúc × 2 dataset = 8 run):

               | Run (`experiment_id`) | Mô hình | Dataset | Nguồn |
               | --- | --- | --- | --- |
               | `faster_rcnn_r50_fpn_imagenet_ua_detrac` | Faster R-CNN (local R50-FPN) | UA-DETRAC | `models` (`vd-trained-models-v3.zip`) |
               | `faster_rcnn_r50_fpn_imagenet_soict` | Faster R-CNN (local R50-FPN) | SOICT | `models` (`vd-trained-models-v3.zip`) |
               | `exp02_fcos_r50_fpn` | FCOS | UA-DETRAC | `models` (`vd-trained-models-v3.zip`) |
               | `exp02_fcos_r50_fpn_soict` | FCOS | SOICT | `models` (`vd-trained-models-v3.zip`) |
               | `exp05_retinanet_r50_fpn` | RetinaNet | UA-DETRAC | `models` (`vd-trained-models-v3.zip`) |
               | `exp05_retinanet_r50_fpn_soict` | RetinaNet | SOICT | `models` (`vd-trained-models-v3.zip`) |
               | `yolo26m_ua_detrac_coco_backbone_musgd` | YOLO26m | UA-DETRAC | `models` (`vd-trained-models-v3.zip`) |
               | `yolo26m_soict_coco_backbone_musgd` | YOLO26m | SOICT | `models` (`vd-trained-models-v3.zip`) |

               Cả 8 run nằm trong Kaggle dataset `models` (`vd-trained-models-v3.zip`, chỉ giữ `best_weights.pth`).
               Không cần `yolo26m.pt` COCO
               hay `ultralytics`; Faster R-CNN cũng không cần tải ImageNet: benchmark tắt `pretrained_backbone` và nạp
               toàn bộ tham số từ weight đã train. Ô "Danh sách run" phải in đủ 8 dòng trước khi đo.
            2. **Accelerator:** GPU T4 ×2. `devices="auto"` dùng mọi GPU: mỗi GPU một tiến trình, chia 8 run
               (trộn đều UA-DETRAC/SOICT), mỗi GPU vẫn chỉ đo **một model một lúc** nên latency không bị lẫn. Log mỗi
               tiến trình có tiền tố `[worker0_cuda0]`/`[worker1_cuda1]`, bảng tổng hợp gộp lại ở cuối.
            3. Chạy **Run All**. Kết quả ở `/kaggle/working/model_benchmark/`: `summary.md`, `summary.csv`, `summary.json`
               và `runs/<name>.json` (đủ metrics, subgroup và latency từng ảnh).

            **mAP** dùng `evaluation.score_thresh` trong config nếu có (YOLO26m: 0.001, như eval lúc train),
            nếu không thì dùng `model.score_thresh`. Ngưỡng thực tế được ghi ở cột `score_thresh`.

            Mô hình mới (DETR, …) chỉ cần được đăng ký trong `src/detectors` và có cùng cấu trúc output;
            build lại notebook bằng `uv run python scripts/build_kaggle_benchmark_notebook.py`.
            """,
            "intro",
            markdown=True,
        ),
        _cell(DEPENDENCY_SOURCE, "dependencies"),
        _cell(
            "## Embedded codebase (`src/`)\nMỗi cell `%%vd_module <name>` là nguyên văn một file trong repo (kiểm tra SHA256).",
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

    loader = LOADER_CORE_SOURCE + '\nprint(f"Loaded {len(EMBEDDED_SOURCES)} embedded modules.")\n'
    cells.extend(
        [
            _cell("EMBEDDED_CONFIGS = " + pprint.pformat(configs, sort_dicts=False, width=100) + "\n", "configs"),
            _cell(loader, "loader"),
            _cell(
                """
                ## Cấu hình (`SETTINGS`)
                - `runs_root`: thư mục chứa các run đã train (tìm đệ quy `resolved_config.json`).
                - `only`: lọc run theo tên (vd. `["soict"]`). Ô kế tiếp in danh sách run tìm được trước khi chạy.
                - `test_stride`: UA-DETRAC mặc định 10 (~5,6k ảnh test, giống eval cuối notebook train); đổi 1 cho holdout đầy đủ.
                - `amp`: `False` đo fp32; `True` đo với fp16 autocast (ghi trong cột precision).
                - `cudnn_benchmark`: `True` để cuDNN tự chọn thuật toán conv nhanh nhất theo kích thước ảnh
                  (warmup trên ảnh đầu hấp thụ thời gian dò; ghi trong `hardware.cudnn_benchmark` và dòng Hardware của bảng).
                - `devices`: `"auto"` = mọi GPU thấy được (T4 ×2 → 2 tiến trình chạy song song); `["cuda:0"]` = một GPU, chạy ngay trong kernel.
                - `max_images`: đặt số nhỏ (vd. 50) để chạy thử nhanh.
                """,
                "settings_intro",
                markdown=True,
            ),
            _cell("SETTINGS = " + pprint.pformat(SETTINGS, sort_dicts=False, width=95) + "\n", "settings"),
            _cell(RESOLVE_SOURCE, "resolve"),
            _cell("## Danh sách run sẽ benchmark", "list_intro", markdown=True),
            _cell(LIST_SOURCE.replace("__SPLIT_CONFIG__", SPLIT_CONFIG_ASSET), "list"),
            _cell("## Chạy benchmark (mỗi GPU một mô hình một lúc)", "run_intro", markdown=True),
            _cell(RUN_SOURCE, "run"),
            _cell("## Bảng tổng hợp", "report_intro", markdown=True),
            _cell(REPORT_SOURCE, "report"),
        ]
    )

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "vd_source_manifest": manifest,
            "vd_config_sha256": {
                rel: hashlib.sha256(text.encode("utf-8")).hexdigest() for rel, text in configs.items()
            },
        },
        "cells": cells,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return notebook


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "notebooks" / NOTEBOOK_NAME)
    args = parser.parse_args(argv)
    notebook = build_notebook(root, args.output)
    print(f"Wrote {args.output} ({len(notebook['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
