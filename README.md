# VehicleDetection

**Topic:** Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control

Khung nghiên cứu và huấn luyện đa mô hình cho bài toán phát hiện phương tiện giao thông theo thời gian thực trên video (so sánh **Faster R-CNN**, **FCOS**, **DETR**, **YOLO** về độ chính xác, tốc độ suy luận và hiệu quả tính toán; làm nền tảng cho phân tích lỗi & cải tiến xe nhỏ / xe bị che khuất).

**Hướng triển khai đã chốt (2026-12-03):** tự viết cả bốn kiến trúc model từ đầu.
FCOS và DETR gốc tự viết đã nối với DataLoader UA-DETRAC, trainer, evaluator và inference ảnh/frame.
Các adapter thư viện còn dùng cho Faster R-CNN, YOLO và các cấu hình tham chiếu của DETR.

## Tài liệu chính

- [Quy trình Git, branch & Pull Request](CONTRIBUTING.md)
- [Lộ trình nghiên cứu, lựa chọn 4 kiến trúc & xử lý dữ liệu video](docs/architecture_and_plan.md)
- [Tóm tắt dữ liệu UA-DETRAC và quyết định dữ liệu v1 (D1–D8)](docs/dataset.md)
- [Cấu hình DataLoader và xem box UA-DETRAC trên server/Kaggle](docs/ua_detrac_usage.md)
- [Tiến độ hiện tại & bước tiếp theo](docs/HANDOFF.md)
- [Ngữ cảnh dự án cho coding agent](AGENTS.md)

## Cấu trúc thư mục

```text
VehicleDetection/
├── configs/
│   ├── ua_detrac_split.json         # Split theo nhóm cảnh & quy tắc dữ liệu v1
│   └── experiments/                 # File cấu hình YAML cho từng mô hình / thí nghiệm
│       ├── smoke_dummy.yaml
│       ├── faster_rcnn_r50_fpn.yaml
│       ├── fcos_r50_fpn.yaml
│       ├── fcos_r50_fpn_soict.yaml
│       ├── retinanet_r50_fpn.yaml
│       ├── retinanet_r50_fpn_soict.yaml
│       ├── detr_r50.yaml
│       ├── yolo11m.yaml
│       └── yolo26m.yaml
├── docs/                            # Tài liệu nghiên cứu, EDA, lộ trình, handoff
├── notebooks/                       # Notebook EDA và notebook Kaggle (train/benchmark)
├── scripts/                         # Script tải, audit, vẽ box và build notebook Kaggle
├── src/                             # Package chính (import qua `src.*`)
│   ├── config/                      # Dataclass config có validate + YAML/CLI overrides
│   ├── data/                        # Hợp đồng batch/target, ResumableBatchSampler, registry (`dummy`, `ua_detrac`, `soict`)
│   ├── models/                      # Kiến trúc mạng: `backbones/` dùng chung, `fcos/`, `retinanet/`, `detr/`, `yolo26m/`
│   ├── detectors/                   # Base (`BaseDetectorAdapter`, `ResNetFPNDetector`), registry và detector adapters
│   ├── ops/                         # Point grids, anchors, IoU, NMS và loss dùng chung
│   ├── training/                    # Trainer chung, MuSGD và target assignment/loss theo model
│   ├── evaluation/                  # DetectionEvaluator (COCO/simple, ignore D6, subgroups D4-D5), speed benchmarker & model benchmark
│   ├── inference/                   # Predictor chung và decode/postprocess theo model
│   ├── traffic/                     # Logic tính chu kỳ đèn giao thông theo số xe TB
│   ├── gui/                         # Web demo đèn giao thông cục bộ
│   └── cli/                         # Entrypoints: train, evaluate, benchmark, compare, infer
└── tests/                           # Bộ unit & end-to-end tests (pytest)
```

## Cài đặt môi trường

Dự án quản lý môi trường bằng [`uv`](https://docs.astral.sh/uv/):

```bash
# 1. Cài đặt cơ bản + công cụ dev (pytest, ruff)
uv sync --group dev

# 2. Cài stack huấn luyện, gồm SciPy để giải Hungarian matching cho DETR
uv sync --group dev --group train

# 3. Cài thêm tùy theo họ mô hình cần chạy
uv sync --group train --group detr   # HuggingFace DETR / Deformable DETR / RT-DETR
uv sync --group train --group yolo   # Ultralytics YOLOv8 / YOLO11
uv sync --group eda                  # Notebook EDA UA-DETRAC
```

Với FCOS hoặc DETR tự viết, dùng `uv sync --locked --group train --group dev`. `pyproject.toml`
là nguồn khai báo dependency; `uv.lock` chốt phiên bản. `requirements.txt` được
xuất từ lock, gồm stack train/evaluate/inference cho FCOS và không gồm các nhóm
`dev`, `eda`, `detr`, `yolo`.

```bash
# Cài trên server/Kaggle bằng pip nếu không dùng uv
python -m pip install -r requirements.txt

# Sau khi sửa dependency: cập nhật lock rồi xuất lại requirements
uv lock
uv export --locked --group train --no-dev --no-hashes --no-emit-project --output-file requirements.txt
```

Không chỉnh tay `requirements.txt`. Trên Kaggle đã có PyTorch CUDA, kiểm tra môi
trường hiện có trước khi cài lại stack train.

## Fine-tune Faster R-CNN trên Kaggle

| Notebook | Kaggle Input | Stride train/val/test | Số bước tối đa | Validation và checkpoint |
| --- | --- | --- | --- | --- |
| [UA-DETRAC](notebooks/train_faster_rcnn_ua_detrac_kaggle.ipynb) | `bratjay/ua-detrac-orig` | 5/10/10 | 36.000 | Mỗi 3.000 bước |
| [SOICT](notebooks/train_faster_rcnn_soict_kaggle.ipynb) | `phamduccuong05/soict-hackathon-coco` | 1/1/1 | 24.000 | Mỗi 2.000 bước |

Variant `resnet50_fpn_local` dùng ResNet-50 ImageNet V1. Stem, `layer1` và BatchNorm được freeze. FPN, RPN và RoI head học từ khởi tạo ngẫu nhiên.

Gắn đúng dataset, bật GPU và Internet để nạp backbone. Chọn `smoke_test=True` để kiểm tra 10 bước. Khi benchmark, dùng `resolved_config.json` và `checkpoints/best_weights.pth` của cùng phiên. [Hướng dẫn benchmark](docs/benchmark_usage.md)

Tạo lại notebook bằng `uv run python scripts/build_kaggle_notebook.py --model faster_rcnn_ua_detrac` hoặc `--model faster_rcnn_soict`.

## Chạy nhanh khung đa mô hình

### 1. Smoke test toàn bộ pipeline (không cần tải dataset hay weights)

```bash
uv run python -m src.cli.train --config configs/experiments/smoke_dummy.yaml
```

### 2. Chạy thử FCOS tự viết với dữ liệu giả

FCOS dùng kiến trúc trong `src/models/fcos/`, loss trong `src/training/fcos/`,
postprocess trong `src/inference/fcos/` và được ghép bởi `src/detectors/fcos.py`.
Xem [hướng dẫn FCOS](docs/fcos_usage.md) để train UA-DETRAC.
RetinaNet tự viết dùng chung ResNet50/FPN trong `src/models/backbones/`; xem
[hướng dẫn RetinaNet](docs/retinanet_usage.md). Notebook Kaggle standalone được
sinh bằng `uv run python scripts/build_kaggle_notebook.py --model fcos|retinanet|all`.

```bash
uv run python -m src.cli.train \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --override data.dataset=dummy \
  --override data.image_size='[64,96]' \
  --override model.pretrained=false \
  --override model.pretrained_backbone=false \
  --override loader.num_workers=0 \
  --max-iterations 4
```

### 3. DETR gốc trên UA-DETRAC

Dùng `configs/experiments/detr_r50.yaml` với các lệnh `train`, `evaluate`, `infer`
và `benchmark` bên dưới. Config dùng ResNet-50 khởi tạo từ ImageNet. Để chạy thử
offline, đặt `model.pretrained_backbone=false`. Khi resume và khi chưa cache
ImageNet, cũng có thể đặt override này vì checkpoint đã chứa backbone.
`data.root` nhận cả cấu trúc thư mục phẳng và cấu trúc lồng cùng tên của Kaggle.
Để thử DETR-R50-DC5 ở độ phân giải ảnh gốc, thêm
`--override model.variant=resnet50_dc5`. Biến thể này dùng C5 stride 16.

### 4. Tiếp tục huấn luyện (resume), đánh giá, benchmark tốc độ và suy luận

```bash
# Resume từ last_checkpoint.pth
uv run python -m src.cli.train \
  --config configs/experiments/smoke_dummy.yaml \
  --resume outputs/exp00_smoke_dummy/checkpoints/last_checkpoint.pth \
  --max-iterations 20

# Đánh giá độc lập
uv run python -m src.cli.evaluate \
  --config configs/experiments/smoke_dummy.yaml \
  --weights outputs/exp00_smoke_dummy/checkpoints/final_weights.pth

# Benchmark tốc độ nhanh trên ảnh tổng hợp (latency mean/p50/p95, FPS, Params, VRAM)
uv run python -m src.cli.benchmark \
  --configs configs/experiments/smoke_dummy.yaml \
  --output outputs/benchmarks/report.json

# Benchmark chuẩn các mô hình đã train trên dữ liệu thật (mAP, Params, GFLOPs, latency từng ảnh, Peak VRAM)
uv run python -m src.cli.compare \
  --runs-root outputs \
  --data-root ua_detrac=data/raw/UA-DETRAC \
  --output-dir outputs/model_benchmark

# Suy luận trên 1 ảnh hoặc thư mục frame video
uv run python -m src.cli.infer \
  --config configs/experiments/smoke_dummy.yaml \
  --weights outputs/exp00_smoke_dummy/checkpoints/final_weights.pth \
  --input path/to/frame.jpg \
  --output outputs/pred.jpg
```

### 5. Kiểm tra chất lượng code

```bash
uv run ruff check src tests
uv run pytest
```

### 5. Demo GUI đèn giao thông thích ứng

Web GUI chạy local (`src/gui/`), bố cục dấu cộng: 4 hướng Bắc/Nam/Đông/Tây và ngã tư ở giữa.
Demo gồm **một chu kỳ** (model không chạy realtime):

1. Model chạy trên 4 video, đếm số xe từng frame; trang phát video gốc (chưa vẽ box).
2. Từ số xe TB mỗi frame của từng hướng, `src/traffic/controller.py` tính chu kỳ tiếp theo: pha Bắc–Nam rồi
   Đông–Tây, mỗi pha Xanh → Vàng 3 s → Đỏ toàn phần 1 s, với
   `xanh = min(60, 10 + 2 × số xe TB của hướng đông hơn trong pha)` (làm tròn giây).
   Trang hiện bảng kế hoạch rồi chạy đúng chu kỳ đó một lần trên ngã tư, kèm đếm ngược.
3. Phát lại 4 video có bounding box và số xe từng frame; phát xong hiện bảng số xe trung bình mỗi hướng. Hết demo.

Chạy ngay bằng **dữ liệu giả** (không cần dataset hay weights): `--mock` tự sinh 4 thư mục frame
tổng hợp vào `data/mock/` (lần đầu, khoảng 5 s) và dùng `MockPredictor` phát lại box đã lưu khi sinh frame.
Bắc–Nam được cho đông xe hơn Đông–Tây để hai pha có thời gian xanh khác nhau.

```bash
python -m src.gui.server --mock      # mở http://127.0.0.1:8000 rồi bấm Process
python -m src.gui.mock --out data/mock --frames 600 --fps 10   # sinh lại dữ liệu giả nếu cần
```

Trang chỉ có nút Process; nguồn, FPS, stride, ngưỡng score đặt bằng tham số dòng lệnh khi khởi động
server (`python -m src.gui.server --help`), thời gian đèn dùng mặc định của `SignalTiming`.

Gắn model thật: bỏ `--mock`, truyền `--config` + `--weights` và thư mục frame/video cho từng hướng.
Server chỉ cần đối tượng có `predict_image(image, score_thresh=...)` trả về `(ảnh, DetectionPrediction)`
như `DetectorPredictor` (xem `src/gui/mock.py`).

```bash
# Weights YOLO26m đã train (Kaggle) và vài frame UA-DETRAC mẫu; cả hai nằm ngoài Git.
# Config yolo26m.yaml và code YOLO26m nằm trên nhánh feat/yolo26m-from-scratch.
kaggle datasets download ghosteater1311/yolo26m-musgd -f yolo26m-ua-detrac-musgd.pth -p checkpoints
kaggle datasets download bratjay/ua-detrac-orig -f DETRAC-Images/DETRAC-Images/MVI_40701/img00001.jpg -p data/demo  # lặp cho từng frame cần

IMG=data/demo/DETRAC-Images/DETRAC-Images
uv run --group train python -m src.gui.server \
  --config configs/experiments/yolo26m.yaml \
  --weights checkpoints/yolo26m-ua-detrac-musgd.pth --device mps \
  --stride 1 --fps 6.25 \
  --north $IMG/MVI_40701 --south $IMG/MVI_40771 --east $IMG/MVI_40851 --west $IMG/MVI_39031
# mở http://127.0.0.1:8000 rồi bấm Process
```

`--device`: `mps` trên Mac, `cuda` trên máy có GPU NVIDIA, `cpu` nếu không có. `--fps` là tốc độ
của chuỗi frame đã lấy mẫu (UA-DETRAC 25 fps, lấy mỗi 4 frame → 6.25).

Nguồn mỗi hướng là thư mục frame (như UA-DETRAC) hoặc file video (cần cài thêm `opencv-python`).
Dùng được với mọi detector đăng ký trong `src.detectors` (config + weights tương ứng);
không có `--weights` thì model chạy với trọng số chưa train. "Số xe" là số xe detector thấy
trong khung hình, chỉ là ước lượng nhu cầu, không phải số xe đếm qua vạch hay hàng chờ.

## Quy trình đóng góp (Git Workflow)

Đọc chi tiết tại [`CONTRIBUTING.md`](CONTRIBUTING.md). Tóm tắt:
- Không commit trực tiếp vào `main` hoặc `dev`.
- Luôn tạo nhánh mới từ `dev` theo quy ước `feat/<ten-feature>` (hoặc `fix/...`, `refactor/...`, `docs/...`).
- Commit theo chuẩn `<commit_type>(<scope>): <message>` và mở Pull Request **vào `dev`**.

## Khám phá dữ liệu UA-DETRAC

- [Tóm tắt dữ liệu và đề xuất tiền xử lý](docs/dataset.md)
- [Notebook EDA](notebooks/ua_detrac_eda.ipynb)

Từ thư mục gốc, chạy `uv sync --group eda` rồi mở notebook trong VS Code và
chọn kernel Python của `.venv/bin/python`. Bản notebook trong Git để trống
output vì có ảnh từ dataset. Sau khi xem, dùng **Clear All Outputs** trước
khi lưu. Nếu dữ liệu nằm ngoài repo, đặt biến môi trường `UA_DETRAC_ROOT` trỏ
tới thư mục chứa ảnh và hai thư mục XML trước khi mở kernel.

Tạo lại cache parquet (`data/raw/eda_cache/`, ngoài Git):
`.venv/bin/python -m scripts.ua_detrac_tables`.

Chạy toàn bộ notebook không cần mở VS Code:

```bash
uv run --group eda --with nbconvert jupyter nbconvert --to notebook --execute \
  notebooks/ua_detrac_eda.ipynb --output-dir /tmp/$USER --output eda_run.ipynb
```

Không chạy `jupyter nbconvert` trực tiếp: trên lab2 lệnh này gọi bản nbconvert
cũ ngoài `.venv` và lỗi khi khởi tạo matplotlib.
