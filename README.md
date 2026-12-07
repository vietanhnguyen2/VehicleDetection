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
│       ├── detr_r50.yaml
│       └── yolo11m.yaml
├── docs/                            # Tài liệu nghiên cứu, EDA, lộ trình, handoff
├── notebooks/                       # Notebook EDA (lưu không kèm output)
├── scripts/                         # Script tải, audit và vẽ box UA-DETRAC
├── src/                             # Package chính (import qua `src.*`)
│   ├── config/                      # Dataclass config có validate + YAML/CLI overrides
│   ├── data/                        # Hợp đồng batch/target, ResumableBatchSampler, dataset registry
│   ├── models/                      # Kiến trúc FCOS và DETR tự viết
│   ├── detectors/                   # Base, registry và ghép model với train/predict
│   ├── ops/                         # Point grids, IoU và NMS dùng chung
│   ├── training/                    # Trainer chung; fcos/ chứa target assignment và loss
│   ├── evaluation/                  # DetectionEvaluator (COCO/simple, ignore D6, subgroups D4-D5) & benchmarker
│   ├── inference/                   # Predictor chung; fcos/ chứa decode và postprocess
│   └── cli/                         # Entrypoints: train, evaluate, benchmark, infer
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

## Chạy nhanh khung đa mô hình

### 1. Smoke test toàn bộ pipeline (không cần tải dataset hay weights)

```bash
uv run python -m src.cli.train --config configs/experiments/smoke_dummy.yaml
```

### 2. Chạy thử FCOS tự viết với dữ liệu giả

FCOS dùng kiến trúc trong `src/models/fcos/`, loss trong `src/training/fcos/`,
postprocess trong `src/inference/fcos/` và được ghép bởi `src/detectors/fcos.py`.
Xem [hướng dẫn FCOS](docs/fcos_usage.md) để train UA-DETRAC.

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

# Benchmark tốc độ (latency mean/p50/p95, FPS), Params và VRAM cho nhiều mô hình cùng lúc
uv run python -m src.cli.benchmark \
  --configs configs/experiments/smoke_dummy.yaml \
  --output outputs/benchmarks/report.json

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
