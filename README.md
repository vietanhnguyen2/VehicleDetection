# VehicleDetection

**Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control**

`VehicleDetection` is a unified, modular PyTorch research framework for training, evaluating, and benchmarking multiple object-detection families on traffic surveillance video. All five core detector architectures—**Faster R-CNN**, **FCOS**, **RetinaNet**, **DETR**, and **YOLO26m**—are implemented **from scratch in PyTorch** behind a single training, evaluation, and speed-benchmarking contract, and connected to a closed-loop adaptive traffic signal control demo.

---

## 1. Problem Statement

Adaptive traffic signal control relies on timely, accurate estimates of directional vehicle demand from fixed roadside and intersection cameras. Deploying object detectors in real-world traffic scenes raises four coupled challenges:

1. **Small and distant vehicles:** Fixed elevated cameras produce strong perspective foreshortening. On UA-DETRAC, `13.0%` of training boxes fall under the COCO small-object threshold (`area < 32^2 px^2`) and `37.2%` fall under the UA-DETRAC small threshold (`sqrt(area) < 50 px`). On urban Vietnamese traffic (SOICT Hackathon 2024), small two-wheeled `motorbike` instances make up `~66%` of all ground-truth boxes.
2. **Heavy occlusion and dense queues:** Vehicles frequently occlude one another in congested lanes or are partially hidden behind poles, trees, and dividers (`19.5%` of UA-DETRAC training boxes and `15.1%` of test boxes are occluded).
3. **Accuracy vs. real-time latency trade-off:** Two-stage, anchor-based, anchor-free, real-time YOLO, and end-to-end transformer detectors exhibit very different Pareto frontiers across mAP, tail latency (`p95`/`p99`), FLOPs, and peak GPU memory.
4. **Protocol consistency and data integrity:** Fair comparison requires evaluating all architectures under identical COCO matching rules, UA-DETRAC ignored-region filtering, and leakage-free camera/scene splits—since random frame-level splits on fixed-camera video leak near-identical frames across `train`/`val`/`test` and severely inflate metrics.

---

## 2. Proposed Solution

We build a single, reproducible end-to-end research pipeline (`src/`) where **every detector shares the exact same data contracts, training loop, evaluation engine, and benchmarking harness**:

- **Unified Detector Interface (`src/detectors/`):** Every model implements `BaseDetectorAdapter` (`compute_loss` + `predict` returning canonical `DetectionPrediction` objects in original image coordinates) and registers via `build_detector(model_config)`. From-scratch local models live in `src/detectors/local/`, while library wrappers for cross-checking live in `src/detectors/reference/`.
- **Clean Architecture Separation:** Network definitions (`src/models/`), target assignment & losses (`src/training/`), shared geometric/loss ops (`src/ops/`), and decoding/post-processing (`src/inference/`) are cleanly decoupled so improvements for small or occluded vehicles can be ablated independently.
- **Standardized Training & Resumability (`src/training/trainer.py`):** Iteration-based training (`global_step`) with AMP support, gradient clipping, warmup-cosine scheduling, periodic validation, early stopping, and atomic full-state checkpoints (`best_weights.pth`, `final_weights.pth`, `last_checkpoint.pth`) that restore model, optimizer, scheduler, AMP scaler, resumable batch sampler cursor, and RNG state across Kaggle 12-hour sessions.
- **Diagnostic Evaluation & Benchmarking (`src/evaluation/`):** A shared `DetectionEvaluator` computes COCO `AP@[.50:.95]`, `AP50`, `AP75`, `AR@100`, per-class AP, ignored-region filtering (Decision D6), and subgroup breakdowns by object size (COCO + UA-DETRAC scales) and occlusion ratio/source (Decisions D4–D5). `src/cli/compare.py` measures accuracy, parameters, GFLOPs, batch-size-1 GPU latency (`mean/p50/p90/p95/p99`, `FPS`), and peak VRAM in a single pass on identical hardware.
- **Zero-Clone Standalone Kaggle Notebooks (`scripts/build_kaggle_notebook.py`):** One deterministic builder embeds all canonical `src/` modules and model YAML configs into self-contained, editable notebooks for **Faster R-CNN**, **FCOS**, **RetinaNet**, **DETR**, and **YOLO26m**—ready for **Run All** on Kaggle GPU with automatic dataset-aware strides and dataset-leakage safety guards.
- **Adaptive Traffic Signal Demo (`src/traffic/`, `src/gui/`):** A local 4-way intersection web GUI consumes any registered detector's frame-level vehicle counts to compute two-phase signal timings (North–South and East–West) via a transparent rule-based controller (`green = min(60, 10 + 2 * mean_vehicles)`).

---

## 3. Datasets & Evaluation Protocol

All experiments are conducted across two complementary traffic datasets—highway/overpass four-wheeled traffic (**UA-DETRAC**) and dense motorbike-heavy urban traffic (**SOICT Hackathon 2024**).

### 3.1 UA-DETRAC (Primary Benchmark)

| Property | Specification |
| --- | --- |
| **Resolution & FPS** | `960 × 540` JPEG frames, 25 fps, fixed roadside cameras |
| **Classes (4)** | `car` (`84.2%` train), `van` (`9.5%`), `bus` (`5.6%`), `others` (`0.6%`) |
| **Official Videos** | 60 train videos (`82,085` XML-annotated frames, `598,281` boxes) / 40 test videos (`56,167` frames, `675,774` boxes) |
| **Scene-Disjoint Split (`configs/ua_detrac_split.json`)** | **52 train videos / 8 validation videos (6 scene groups) / 40 holdout test videos** — zero scene overlap across splits |
| **Frame Sampling** | Default `stride=10` on train (`6,731` frames) and val (`1,501` frames), preserving class/size/occlusion distributions (`stride=5` also used in Faster R-CNN YAML); holdout test supports `stride=1` (`56,167` frames) or `stride=10` (`~5.6k` frames) for fast Kaggle evaluation |
| **Ignored Regions (D6)** | Gray-masked during training (`mask_ignored_on_train=true`); during evaluation, detections and GT boxes overlapping ignored regions by `>= 50%` are ignored |
| **Subgroup Diagnostics (D4–D5)** | Size groups (COCO `<32^2`, `<96^2`, `>=96^2 px^2` and UA-DETRAC `<50`, `50–150`, `>150 px`) and occlusion groups (`none=0`, `partial=(0, 0.5]`, `heavy>0.5`; separated by `vehicle` vs. `background` occluder) |

Full EDA, audit checks (`140,131` verified JPEGs), and Data Decisions D1–D8 are documented in [docs/dataset.md](docs/dataset.md).

### 3.2 SOICT Hackathon 2024 Traffic Dataset (Dense Urban & Motorbike Domain)

| Property | Original Roboflow Export (`v1` — Seen-Camera) | Scene-Disjoint Diagnostic (`SOICT_HACKATHON_DATA_ver2` — Unseen-Camera) |
| --- | --- | --- |
| **Resolution & Format** | `1280 × 720`, Roboflow COCO JSON export (`stride=1/1/1`, no ignored regions / occlusion tags) | Identical Roboflow COCO JSON layout (`stride=1/1/1`, directly compatible with `SOICTDataset`) |
| **Classes (4)** | `car`, `motorbike` (`~66%` of boxes), `tourist bus`, `truck` | Same 4 classes (`6,892` total images, `99,068` total boxes) |
| **Split Breakdown** | `4,804` train / `1,407` valid / `681` test | **4/1/1 scene-disjoint:** `4,892` train (`cam_01`, `cam_02`, `cam_04`, `cam_09`, `cam_10`) / `1,000` valid (`cam_06`) / `1,000` test (`cam_07`) |
| **Data-Leakage Note** | All 7 fixed cameras (`cam_01, 02, 04, 06, 07, 09, 10`) appear in all 3 splits (`80.8–88.5%` of `valid` and `65.0–73.8%` of `test` frames are 1 frame away from a `train` frame of the same camera; `100%` within `<= 5` frames). Reflects **fixed-camera / seen-scene** accuracy. | `cam_01` (day) and `cam_02` (dusk/night) share the same fixed camera viewpoint (`r = 0.83`) and are grouped into one training scene. Zero camera overlap across splits; measures **unseen-camera generalization** and quantifies the leakage gap against `v1`. |

### 3.3 Evaluation & Speed Benchmarking Protocol

- **Accuracy:** Primary metric is COCO `AP@[.50:.95]` (101-point interpolation, `max_detections=100`), reported alongside `AP50`, `AP75`, `AR@100`, per-class AP, size groups (`AP_S`, `AP_M`, `AP_L`), and occlusion groups (UA-DETRAC only).
- **Efficiency (`src/cli/compare.py`):** Evaluated one model at a time on the same GPU with `batch_size=1`, `torch.inference_mode()`, 20 warmup frames, and `torch.cuda.synchronize()` around `model.predict` (normalization + forward pass + decode/NMS; image disk I/O excluded). Reports `mean/std/p50/p90/p95/p99` latency (ms), `FPS`, parameter count, `GFLOPs` (PyTorch FLOP counter, excluding NMS), and peak VRAM.

---

## 4. Models

All **five detector paradigms** are implemented **from scratch in PyTorch** (`src/detectors/local/`), alongside optional library adapters (`src/detectors/reference/`) kept strictly for verification and reference:

| Model | Paradigm | Implementation | Backbone & Init | Training Recipe (Default Preset) | Post-Processing | Configs |
| --- | --- | --- | --- | --- | --- | --- |
| **Faster R-CNN** | Two-stage, anchor-based (RPN + RoIAlign) | **From scratch** (`src/models/faster_rcnn/`, `src/detectors/local/faster_rcnn.py`) | Shared local `ResNet-50-FPN` (`P2–P6`, ImageNet V1 `resnet50_fpn_local` or scratch GroupNorm `resnet50_fpn_gn_scratch`) | `SGD`, `lr=0.005`, warmup-cosine, `36,000` (UA-DETRAC) / `24,000` (SOICT) iters, `batch=4`, AMP | RPN NMS (`0.7`) + per-class box NMS (`0.6`) | [faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml](configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml), [faster_rcnn_r50_fpn_imagenet_soict.yaml](configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml) |
| **FCOS** | One-stage, anchor-free | **From scratch** (`src/models/fcos/`, `src/detectors/local/fcos.py`) | Shared local `ResNet-50-FPN` (`P3–P7`, ImageNet V1 backbone, 3 trainable stages, frozen BN) | `SGD`, `lr=0.005`, warmup-cosine, `15,000` iters, `batch=4`, AMP | Per-class NMS (`iou=0.6`) | [fcos_r50_fpn.yaml](configs/experiments/fcos_r50_fpn.yaml), [fcos_r50_fpn_soict.yaml](configs/experiments/fcos_r50_fpn_soict.yaml) |
| **RetinaNet** | One-stage, anchor-based (Focal Loss) | **From scratch** (`src/models/retinanet/`, `src/detectors/local/retinanet.py`) | Shared local `ResNet-50-FPN` (`P3–P7`, ImageNet V1 backbone, 3 trainable stages, frozen BN) | `SGD`, `lr=0.005`, warmup-cosine, `15,000` iters, `batch=4`, AMP, Smooth L1 (`beta=1/9`) | Per-class NMS (`iou=0.5`) | [retinanet_r50_fpn.yaml](configs/experiments/retinanet_r50_fpn.yaml), [retinanet_r50_fpn_soict.yaml](configs/experiments/retinanet_r50_fpn_soict.yaml) |
| **DETR** | End-to-end Transformer (set prediction) | **From scratch** (`src/models/detr/`, `src/detectors/local/detr.py`) | Shared local `ResNet-50` / `ResNet-50-DC5` (ImageNet V1 backbone, 6+6 transformer, 100 queries) | `AdamW`, `lr=1e-4` (`backbone_lr=1e-5`), Hungarian matching + L1/GIoU, `20,000` iters, `batch=4`, AMP | **NMS-free** (direct softmax + score filter) | [detr_r50.yaml](configs/experiments/detr_r50.yaml), [detr_r50_soict.yaml](configs/experiments/detr_r50_soict.yaml) |
| **YOLO26m** | Real-time one-stage, anchor-free | **From scratch** (`src/models/yolo26m/`, `src/detectors/local/yolo26m.py`) | Local YOLO26m backbone fine-tuned from SHA-256-verified COCO layers `0–10`; local neck & dual heads from scratch | `MuSGD` (`3x` cls tower LR), `lr=0.005`, `ProgLoss` (O2M→O2O), `15,000` (UA-DETRAC) / `24,000` (SOICT) iters, `batch=4`, AMP | **NMS-free** one-to-one head (`topk` decode) | [yolo26m.yaml](configs/experiments/yolo26m.yaml), [yolo26m_soict.yaml](configs/experiments/yolo26m_soict.yaml) |
| **Reference Adapters** | Torchvision / Ultralytics / HuggingFace | Library adapters (`src/detectors/reference/`) | Torchvision Faster R-CNN v2, Ultralytics YOLOv11m, HuggingFace DETR | Cross-checking & reference benchmarks | Library default | [faster_rcnn_r50_fpn.yaml](configs/experiments/faster_rcnn_r50_fpn.yaml), [yolo11m.yaml](configs/experiments/yolo11m.yaml) |

Detailed architecture and verification notes are available in [docs/faster_rcnn_usage.md](docs/faster_rcnn_usage.md), [docs/fcos_usage.md](docs/fcos_usage.md), [docs/retinanet_usage.md](docs/retinanet_usage.md), [docs/detr_usage.md](docs/detr_usage.md), and [docs/yolo_usage.md](docs/yolo_usage.md).

---

## 5. Results

> **Status:** Final cross-model benchmark tables (`mAP`, `AP50`, `AP_S`, `GFLOPs`, `Latency`, `FPS`) are being consolidated from Kaggle runs via `notebooks/benchmark_models_kaggle.ipynb` and will be populated below once all test evaluations and the SOICT v2 leakage-diagnostic run complete. Cells marked `TBD` have not yet been recorded in the repository; no placeholder metrics are fabricated.

### 5.1 UA-DETRAC Benchmark (Holdout Test Split, `960 × 540`)

*Hardware / Precision / Eval Threshold: `TBD` (to be filled from `outputs/model_benchmark/summary.json` under identical GPU and threshold settings).*

| Model | Init | mAP@[.50:.95] | AP50 | AP75 | AP_S | AP_M | AP_L | Params (M) | GFLOPs | Latency (ms, BS=1) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN (R50-FPN, local) | ImageNet backbone | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| FCOS (R50-FPN) | ImageNet backbone | TBD | TBD | TBD | TBD | TBD | TBD | 36.25\* | TBD | TBD | TBD |
| RetinaNet (R50-FPN) | ImageNet backbone | TBD | TBD | TBD | TBD | TBD | TBD | 36.39\* | TBD | TBD | TBD |
| DETR (R50) | ImageNet backbone | TBD† | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| YOLO26m | COCO backbone (L0–10) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

*\*Parameter counts verified via strict weight load in local CPU benchmark check (`docs/HANDOFF.md`, 2026-12-13).*
*†Note: The initial UA-DETRAC DETR baseline stopped early at 12,000 iterations (`val mAP ≈ 0.01%`) and is currently under convergence investigation.*

### 5.2 SOICT Hackathon 2024 Benchmark (`1280 × 720`)

Results on `v1` (original Roboflow frame split) and `v2` (`SOICT_HACKATHON_DATA_ver2` scene-disjoint 4/1/1 split) are strictly separated because `v1` evaluates on **seen cameras** whereas `v2` evaluates on **unseen cameras** (`cam_06` val, `cam_07` test).

#### A. Original Roboflow Split (`v1` — Seen-Camera Benchmark)

| Model | mAP@[.50:.95] | AP50 | AP_car | AP_motorbike | AP_bus | AP_truck | AP_S | Latency (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN (R50-FPN, local) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| FCOS (R50-FPN) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| RetinaNet (R50-FPN) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| DETR (R50) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| YOLO26m | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

#### B. Scene-Disjoint Split (`SOICT_HACKATHON_DATA_ver2` — Unseen-Camera Leakage Diagnostic)

| Model | Split | mAP@[.50:.95] | AP50 | AP_S | Delta vs. `v1` (mAP) |
| --- | --- | ---: | ---: | ---: | ---: |
| Representative Model (`TBD`) | `val` (`cam_06`, 1,000 imgs) | TBD | TBD | TBD | TBD |
| Representative Model (`TBD`) | `test` (`cam_07`, 1,000 imgs) | TBD | TBD | TBD | TBD |

### 5.3 Verified Engineering & Data Findings (Completed)

- **SOICT Data-Leakage Audit:** Auditing all `6,892` images / `99,068` boxes of `SOICT_Hackathon_Data` confirmed frame-level leakage across all 7 cameras (`80.8–88.5%` of `valid` and `65.0–73.8%` of `test` frames sit 1 frame from a `train` frame of the same camera) and identified `cam_01` (day) and `cam_02` (night) as the same fixed camera (`r = 0.83`), motivating the 4/1/1 scene-disjoint diagnostic split.
- **From-Scratch Architecture Parity:** All five local architectures (`Faster R-CNN`, `FCOS`, `RetinaNet`, `DETR`, `YOLO26m`) are verified by unit, component, dataloader, evaluator, and isolated no-checkout notebook tests under `tests/`.

---

## 6. How to Run the Project

### 6.1 Repository Structure

```text
VehicleDetection/
├── configs/
│   ├── ua_detrac_split.json                         # Scene-disjoint UA-DETRAC split & Data Decisions v1
│   └── experiments/                                 # YAML presets for UA-DETRAC & SOICT
│       ├── smoke_dummy.yaml
│       ├── faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml / faster_rcnn_r50_fpn_imagenet_soict.yaml
│       ├── fcos_r50_fpn.yaml                        / fcos_r50_fpn_soict.yaml
│       ├── retinanet_r50_fpn.yaml                   / retinanet_r50_fpn_soict.yaml
│       ├── detr_r50.yaml                            / detr_r50_soict.yaml
│       ├── yolo26m.yaml                             / yolo26m_soict.yaml
│       ├── faster_rcnn_r50_fpn.yaml                 # Reference Torchvision adapter preset
│       └── yolo11m.yaml                             # Reference Ultralytics adapter preset
├── docs/                                            # Architecture plan, EDA summary, per-model guides, HANDOFF
├── notebooks/                                       # Standalone Kaggle train/benchmark notebooks & EDA
│   ├── train_faster_rcnn_kaggle.ipynb
│   ├── train_fcos_kaggle.ipynb
│   ├── train_retinanet_kaggle.ipynb
│   ├── train_detr_kaggle.ipynb
│   ├── train_yolo26m_kaggle.ipynb
│   ├── benchmark_models_kaggle.ipynb
│   └── ua_detrac_eda.ipynb
├── scripts/                                         # Dataset audit/download/preview & Kaggle notebook builders
├── src/
│   ├── config/                                      # Validated dataclasses + YAML & dot-path CLI overrides
│   ├── data/                                        # Contracts, transforms, ResumableBatchSampler (`dummy`, `ua_detrac`, `soict`)
│   ├── models/                                      # Shared `backbones/` + from-scratch `faster_rcnn/`, `fcos/`, `retinanet/`, `detr/`, `yolo26m/`
│   ├── detectors/                                   # Base/registry; `local/` (from-scratch) & `reference/` (library adapters)
│   ├── ops/                                         # Point grids, anchors, IoU, NMS, Focal/GIoU losses
│   ├── training/                                    # Unified Trainer, MuSGD, and per-model target assignment & losses
│   ├── evaluation/                                  # DetectionEvaluator (COCO, D6 ignore, D4–D5 subgroups) & ModelBenchmark
│   ├── inference/                                   # Unified DetectorPredictor & per-model post-processors
│   ├── traffic/                                     # Two-phase adaptive traffic signal timing controller
│   ├── gui/                                         # Local 4-way intersection web demo server
│   └── cli/                                         # Entrypoints: train, evaluate, benchmark, compare, infer
└── tests/                                           # Automated pytest suite (unit, contract, and isolated notebook tests)
```

### 6.2 Environment Setup

Dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`):

```bash
# Core dev tools (pytest, ruff) + full training stack (PyTorch, Torchvision, pycocotools, SciPy, Matplotlib)
uv sync --locked --group dev --group train

# Optional model / EDA groups
uv sync --group train --group yolo   # Ultralytics (required for YOLO26m MuSGD & yolo26m.pt loader)
uv sync --group train --group detr   # HuggingFace DETR reference adapter
uv sync --group eda                  # UA-DETRAC EDA notebook
```

For environments without `uv` (e.g., university servers), install from the lock-exported requirements file (do not hand-edit `requirements.txt`):

```bash
python -m pip install -r requirements.txt
```

### 6.3 Quick Smoke Test (No Dataset or Weights Required)

Verify the full training, validation, checkpointing, and logging pipeline locally in seconds:

```bash
uv run python -m src.cli.train --config configs/experiments/smoke_dummy.yaml
```

### 6.4 Training & Benchmarking on Kaggle (Recommended)

All five training notebooks in `notebooks/` are **fully standalone** (no `git clone` or external code ZIP required—all `src/` modules and configs are embedded directly as editable cells):

1. Upload one of:
   - [notebooks/train_faster_rcnn_kaggle.ipynb](notebooks/train_faster_rcnn_kaggle.ipynb)
   - [notebooks/train_fcos_kaggle.ipynb](notebooks/train_fcos_kaggle.ipynb)
   - [notebooks/train_retinanet_kaggle.ipynb](notebooks/train_retinanet_kaggle.ipynb)
   - [notebooks/train_detr_kaggle.ipynb](notebooks/train_detr_kaggle.ipynb)
   - [notebooks/train_yolo26m_kaggle.ipynb](notebooks/train_yolo26m_kaggle.ipynb)
2. Attach your dataset in Kaggle **Input**:
   - **UA-DETRAC:** `bratjay/ua-detrac-orig` (`SETTINGS["dataset"] = "ua_detrac"`).
   - **SOICT (`v1` or `SOICT_HACKATHON_DATA_ver2`):** attach a single SOICT dataset and set `SETTINGS["dataset"] = "soict"` (leave `train_stride/val_stride/test_stride = None` for automatic `1/1/1` strides, and leave `soict_data_root = None` to auto-detect—or set an explicit path if multiple SOICT datasets are attached).
3. Select **Accelerator → GPU (T4 / P100)** and enable **Internet** (for ImageNet/COCO backbone weights, `pycocotools`, and—for YOLO26m—`ultralytics`).
4. Run a fast sanity check first (`SETTINGS["smoke_test"] = True`, 10 iterations), then set `smoke_test = False` and click **Run All**.
5. **Cross-model benchmarking on Kaggle:** upload [notebooks/benchmark_models_kaggle.ipynb](notebooks/benchmark_models_kaggle.ipynb), attach the datasets plus the saved training outputs (`resolved_config.json` + `checkpoints/best_weights.pth`), select GPU, and click **Run All** (see [docs/benchmark_usage.md](docs/benchmark_usage.md)).

To rebuild notebooks deterministically after modifying `src/` or `configs/`:

```bash
uv run python scripts/build_kaggle_notebook.py --model all
uv run python scripts/build_kaggle_benchmark_notebook.py
```

### 6.5 Local CLI Workflows

```bash
# Train any registered model (example: local FCOS on synthetic dummy data)
uv run python -m src.cli.train \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --override data.dataset=dummy \
  --override data.image_size='[64,96]' \
  --override model.pretrained=false \
  --override model.pretrained_backbone=false \
  --override loader.num_workers=0 \
  --max-iterations 4

# Resume training from a full checkpoint
uv run python -m src.cli.train \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --resume outputs/exp02_fcos_r50_fpn/checkpoints/last_checkpoint.pth \
  --max-iterations 15000

# Standalone evaluation on val or test split
uv run python -m src.cli.evaluate \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --weights outputs/exp02_fcos_r50_fpn/checkpoints/best_weights.pth \
  --split test

# Unified multi-model benchmark (mAP, Params, GFLOPs, batch-size-1 latency, Peak VRAM)
uv run python -m src.cli.compare \
  --runs-root outputs \
  --data-root ua_detrac=data/raw/UA-DETRAC \
  --data-root soict=SOICT_Hackathon_Data \
  --split-config configs/ua_detrac_split.json \
  --test-stride ua_detrac=10 \
  --output-dir outputs/model_benchmark

# Synthetic speed benchmark on a single config
uv run python -m src.cli.benchmark \
  --configs configs/experiments/fcos_r50_fpn.yaml \
  --output outputs/benchmarks/report.json

# Inference on a single image or folder of video frames
uv run python -m src.cli.infer \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --weights outputs/exp02_fcos_r50_fpn/checkpoints/best_weights.pth \
  --input path/to/frame.jpg \
  --output outputs/pred.jpg
```

*Model variant tips:* pass `--override model.variant=resnet50_dc5` with [configs/experiments/detr_r50.yaml](configs/experiments/detr_r50.yaml) for DETR-R50-DC5 (`stride=16`), or `--override model.variant=resnet50_fpn_gn_scratch` for GroupNorm Faster R-CNN from random init. For local YOLO26m with COCO backbone initialization, download `yolo26m.pt` (`v8.4.0` release) to `weights/yolo26m.pt` (see [docs/yolo_usage.md](docs/yolo_usage.md)).

### 6.6 Adaptive Traffic Signal Web GUI Demo

Run the local 4-way intersection demo (`src/gui/` + `src/traffic/`) to visualize one complete signal cycle computed from detected vehicle counts across North/South/East/West approaches:

```bash
# Instant mock mode (auto-generates synthetic frames in data/mock/, no dataset/weights required)
uv run python -m src.gui.server --mock
# Open http://127.0.0.1:8000 and click "Process"
```

Run with real trained detector weights (works with any detector registered in `src.detectors`, frame folders, or video files with `opencv-python`):

```bash
IMG=data/demo/DETRAC-Images/DETRAC-Images
uv run --group train python -m src.gui.server \
  --config configs/experiments/yolo26m.yaml \
  --weights checkpoints/yolo26m-ua-detrac-musgd.pth \
  --device cuda --stride 1 --fps 6.25 \
  --north $IMG/MVI_40701 --south $IMG/MVI_40771 \
  --east  $IMG/MVI_40851 --west  $IMG/MVI_39031
```

*Note: Frame-level detected vehicle count serves as a demand proxy for the single-cycle demonstration, not a calibrated line-crossing flow or physical queue length.*

### 6.7 Code Quality, Tests & Documentation

```bash
uv run ruff check src tests scripts
uv run pytest
```

**Further Documentation:**
- [CONTRIBUTING.md](CONTRIBUTING.md) — Git branching model, commit conventions, and PR workflow (branch from `dev`, target `dev`, never commit datasets/weights/notebook outputs)
- [docs/architecture_and_plan.md](docs/architecture_and_plan.md) — Research roadmap and benchmark design
- [docs/dataset.md](docs/dataset.md) — UA-DETRAC audit, EDA, and Data Decisions v1 (D1–D8)
- [docs/ua_detrac_usage.md](docs/ua_detrac_usage.md) — UA-DETRAC DataLoader configuration and box preview
- [docs/benchmark_usage.md](docs/benchmark_usage.md) — Unified accuracy & latency benchmarking guide
- [docs/faster_rcnn_usage.md](docs/faster_rcnn_usage.md) · [docs/fcos_usage.md](docs/fcos_usage.md) · [docs/retinanet_usage.md](docs/retinanet_usage.md) · [docs/detr_usage.md](docs/detr_usage.md) · [docs/yolo_usage.md](docs/yolo_usage.md) — Per-model implementation & training guides
- [docs/HANDOFF.md](docs/HANDOFF.md) — Chronological engineering log and next steps
- [AGENTS.md](AGENTS.md) — Project research discipline and coding-agent guidelines
