# Multi-Model Architecture & Research Plan

> Tài liệu này tổng hợp lộ trình thực hiện dự án **Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control**, lựa chọn 4 họ kiến trúc detector để benchmark, phân tích sự khác biệt giữa xử lý dữ liệu video và ảnh tĩnh (liên kết trực tiếp với kết quả audit UA-DETRAC trong [`docs/dataset.md`](dataset.md)), và kiến trúc code base đa mô hình trong `src/`.

**Quyết định mới nhất (2026-12-03):** cả Faster R-CNN, FCOS, DETR và YOLO sẽ được tự triển khai từ đầu,
thay vì dùng detector dựng sẵn từ Torchvision, Hugging Face hoặc Ultralytics.
Nhánh hiện tại cung cấp hạ tầng dùng chung và các adapter thư viện ban đầu; việc triển khai bốn model
tự viết là công việc tiếp theo. Các tên checkpoint, phiên bản thư viện và recipe bên dưới là tham khảo
của khung hiện tại, không phải lựa chọn triển khai cuối đã được duyệt.

## 1. Lộ trình thực hiện từng bước

Lộ trình bám sát proposal gốc trong [`AGENTS.md`](../AGENTS.md) và trạng thái thực tế trong [`docs/HANDOFF.md`](HANDOFF.md):

| Giai đoạn | Branch gợi ý | Nội dung chính | Đầu ra / Bằng chứng |
| --- | --- | --- | --- |
| **Phase 0: Dữ liệu & EDA** ✅ | *(đã hoàn tất trên `main`)* | Tải UA-DETRAC, audit 140.131 JPEG + 100 XML, chốt quy tắc dữ liệu v1 (D1–D8) & chia validation theo nhóm cảnh (`configs/ua_detrac_split.json`). | `docs/dataset.md`, `configs/ua_detrac_split.json`, `notebooks/ua_detrac_eda.ipynb` |
| **Phase 1: Khung code đa model** 🚧 | `feat/multi-model-framework` | Xây dựng base code chung cho mọi detector (config dataclass + YAML, `BaseDetectorAdapter` + registry, `Trainer` hỗ trợ AMP/resume/early-stop/timing, `DetectionEvaluator` hỗ trợ D4/D5/D6, speed/VRAM benchmarker, CLI, test suite). | `src/`, `configs/experiments/`, `tests/`, `CONTRIBUTING.md` |
| **Phase 2: Luồng dữ liệu UA-DETRAC** | `feat/ua-detrac-dataloader` | Cài đặt `UADetracDataset` theo D1–D8 (4 lớp, stride sampling, tô xám vùng ignore khi train, giữ metadata `ignored_regions` + `occlusion_ratio` + `occlusion_source` + `video_id`), đăng ký vào `DATASET_REGISTRY["ua_detrac"]`, xuất COCO JSON / YOLO TXT kiểm chứng trực quan. | `src/data/ua_detrac.py`, script kiểm chứng overlay, test split/no-leakage |
| **Phase 3: Benchmark 4 baseline (RQ1)** | `feat/baseline-benchmark` | Huấn luyện & đánh giá đủ 4 họ kiến trúc (**Faster R-CNN**, **FCOS**, **DETR**, **YOLO**) trên cùng split & protocol đánh giá; đo mAP@[.50:.95], AP50, AP_S/M/L, latency (mean/p50/p95), FPS, Params, VRAM trên cùng phần cứng (RTX 3090). | Bảng so sánh accuracy–latency–VRAM, `benchmark.json`, checkpoints/logs |
| **Phase 4: Phân tích lỗi xe nhỏ & che khuất (RQ2)** | `feat/error-analysis` | Tách kết quả theo kích thước (COCO & DETRAC), mức che khuất (`none`/`partial`/`heavy`), nguồn che (`vehicle` vs `background`), phân tích FP/FN ở mép ảnh và mật độ cao, chọn ví dụ định tính có hệ thống. | Báo cáo phân tích lỗi, biểu đồ subgroup, giả thuyết cải tiến |
| **Phase 5: Đề xuất cải tiến & Ablation (RQ3–RQ4)** | `feat/small-occluded-improvement` | Triển khai phương pháp cải tiến nhắm trực tiếp vào bottleneck của Phase 4 (ví dụ: P2 high-res neck / SAHI-like region crop cho dải `cy < 100 px`, occlusion-aware loss / soft-NMS / temporal feature aggregation), chạy ma trận ablation đầy đủ (Baseline, +A, +B, +A+B), kiểm tra độ ổn định nhiều seed & bootstrap theo video. | Ma trận ablation, sensitivity analysis, đối chứng compute tương đương |
| **Phase 6: Video Tracking, Counting & Signal Control (RQ5)** | `feat/tracking-counting`, `feat/adaptive-signal-control` | Nối detector vào tracker đa đối tượng (ByteTrack/BoT-SORT) trên chuỗi frame liên tục (25 fps), định nghĩa vạch đếm & ước lượng hàng chờ; đánh giá tác động của cải tiến detector lên sai số đếm và mô phỏng điều khiển đèn thích ứng (so với chu kỳ cố định). | Module `src/tracking/`, `src/control/`, báo cáo sai số đếm & thời gian chờ |
| **Phase 7: Tổng hợp & Paper** | `docs/paper-draft` | Viết paper từ kết quả đã kiểm chứng (liên kết Claim → RQ → Experiment ID → Script tổng hợp). | `docs/literature_review.md`, `docs/experiments.md`, `docs/paper_outline.md` |

---

## 2. Lựa chọn 4 họ kiến trúc Detector để Benchmark

Mục tiêu của benchmark không phải so sánh một con số mAP đơn lẻ mà là phân tích đánh đổi **Accuracy – Latency – Computational Efficiency** trên 4 trường phái thiết kế đại diện cho object detection hiện đại:

| Họ kiến trúc | Đại diện đề xuất (Config preset) | Trường phái | Điểm mạnh chính | Điểm yếu / Rủi ro trên UA-DETRAC | Công thức train chuẩn (Recipe) |
| --- | --- | --- | --- | --- | --- |
| **Faster R-CNN** | `Faster R-CNN ResNet50-FPN v2` (`configs/experiments/faster_rcnn_r50_fpn.yaml`) | Two-stage, anchor-based (RPN + RoIAlign) | Độ chính xác vùng cục bộ cao; RPN + FPN xử lý tốt nhiều tỉ lệ; benchmark chuẩn kinh điển để đối chứng. | Chậm nhất trong 4 họ do 2 giai đoạn + NMS; nhạy cảm với kích thước anchor cho xe nhỏ nếu không kiểm soát độ phân giải đầu vào. | SGD + momentum 0.9, WarmupCosineLR, pretrained COCO weights, AMP FP16. |
| **FCOS** | `FCOS ResNet50-FPN` (`configs/experiments/fcos_r50_fpn.yaml`) | One-stage, anchor-free (per-pixel dense prediction) | Không phụ thuộc siêu tham số anchor; kiến trúc FPN gọn, dễ can thiệp head/neck/loss cho thí nghiệm cải tiến (ví dụ P2 head, IoU quality branch). | Nhạy cảm với xe chồng lấp dày và xe nhỏ rơi vào biên stride P3 (stride 8); centerness mặc định có thể phạt box amodal bị che khuất. | SGD + momentum 0.9, WarmupCosineLR, `center_sampling_radius=1.5`, AMP FP16. |
| **DETR** | `Deformable DETR R50` hoặc `RT-DETR R50` (`configs/experiments/detr_r50.yaml`) | End-to-end Transformer (set prediction, Hungarian matching, không NMS) | Không cần NMS; học ngữ cảnh toàn cục tốt (hữu ích khi đoán box amodal của xe bị nền/xe khác che khuất); RT-DETR đạt tốc độ real-time. | DETR gốc hội tụ chậm và yếu ở vật thể nhỏ (1 feature scale) — vì vậy **Deformable DETR** (multi-scale deformable attention) hoặc **RT-DETR** (hybrid encoder real-time) phù hợp hơn nhiều cho xe nhỏ & real-time; cần AdamW + differential `backbone_lr` (thường bằng 0.1× head LR). | AdamW (`lr=1e-4`, `backbone_lr=1e-5`, `weight_decay=1e-4`), grad clip `0.1`, WarmupCosineLR. |
| **YOLO** | `YOLO11m` hoặc `YOLOv8m` (`configs/experiments/yolo11m.yaml`) | One-stage real-time CNN (anchor-free decoupled head + DFL) | Tốc độ suy luận (FPS) rất cao và VRAM thấp — ứng viên mạnh nhất cho yêu cầu real-time của đèn giao thông; hệ sinh thái augmentation mạnh (mosaic, scale jitter). | Độ phân giải mặc định 640×640 làm giảm mạnh kích thước hiệu dụng của xe nhỏ trên ảnh 960×540 (xem mục 3); cần kiểm soát biến độ phân giải khi so sánh công bằng với Faster R-CNN/FCOS/DETR. | AdamW/SGD theo Ultralytics recipe, letterbox resolution được ghi rõ trong protocol. |

### Nguyên tắc so sánh công bằng (Fair-Comparison Protocol)

Theo [`AGENTS.md`](../AGENTS.md) mục 7 và kết quả EDA trong [`docs/dataset.md`](dataset.md):
1. **Không ép chung 1 optimizer cho mọi kiến trúc** (ví dụ Faster R-CNN/FCOS dùng SGD, DETR dùng AdamW + `backbone_lr`), nhưng **bắt buộc dùng chung**: tập train/val/test (`configs/ua_detrac_split.json`), quy tắc ignore D6/D7, bộ `DetectionEvaluator` (mAP COCO trên toạ độ ảnh gốc 960×540), và phần cứng đo latency/VRAM.
2. **Kiểm soát biến độ phân giải đầu vào**: EDA chỉ ra rằng cùng 1 ảnh gốc 960×540, tỷ lệ xe nhỏ (< 32² px²) sau resize nhảy từ **34,8%** (cạnh dài 640 kiểu YOLO) xuống **13,0%** (ảnh gốc) và **3,0%** (cạnh ngắn 800 kiểu Faster R-CNN/FCOS). Do đó:
   - Mọi metric `AP_small / AP_medium / AP_large` **luôn tính trên toạ độ ảnh gốc 960×540** (Quyết định D4).
   - Công bố rõ độ phân giải đầu vào của từng cấu hình, và chạy một thí nghiệm kiểm soát cùng độ phân giải (ví dụ cùng 640 hoặc cùng 960×540) để tách hiệu ứng kiến trúc khỏi hiệu ứng độ phân giải.

---

## 3. Xử lý Dataset Video khác gì so với Object Detection trên Ảnh tĩnh?

Trong bài toán video giao thông (cụ thể là UA-DETRAC: 100 video, 140.131 frame 960×540 @ 25 fps), nếu coi video như một tập ảnh độc lập sẽ dẫn đến **data leakage nghiêm trọng, đánh giá sai lệch và lãng phí compute**. Bảy điểm khác biệt cốt lõi:

| Khía cạnh | Ảnh tĩnh (COCO / Pascal VOC) | Video giao thông (UA-DETRAC) | Cách xử lý trong dự án |
| --- | --- | --- | --- |
| **1. Chia tập Train / Val / Test** | Chia ngẫu nhiên theo từng ảnh. | **Cấm chia ngẫu nhiên theo frame**: hai frame kề nhau (cách 40 ms) gần như giống hệt cả bối cảnh lẫn vị trí xe (IoU trung vị 0,86 ở $k=1$). Chia theo frame gây leakage nặng, làm Val mAP cao giả tạo. | Chia ở cấp **nhóm cảnh / camera (scene group)**: 60 video train gom thành 19 nhóm cảnh, Val lấy trọn 6 nhóm (8 video), Test giữ nguyên 40 video holdout (Quyết định D2). |
| **2. Dư thừa theo thời gian (Temporal Redundancy)** | Mỗi ảnh mang nội dung cảnh khác nhau. | Ở 25 fps, xe dừng hoặc chạy chậm lặp lại hàng trăm frame liên tiếp (45,5% box test là xe dừng). Train trên mọi frame làm chậm 10× mà không tăng đa dạng cảnh và dễ overfit xe đứng yên. | Áp dụng **stride sampling chỉ cho tập train/val detection** (stride 10 giữ ≥ 99,6% số track mà giảm 10× số frame; stride 5–10 chốt theo ngân sách GPU), nhưng **giữ đủ 100% frame liên tục (stride 1)** cho đánh giá test và tracking/đếm xe (Quyết định D3). |
| **3. Vùng bỏ qua cấp video (`ignored_region`)** | Ít khi có vùng ignore cố định theo camera (chỉ có `iscrowd` cấp object). | Camera cố định có vùng xa / bãi đỗ ven đường chứa nhiều xe không được gán nhãn (chiếm 7,7%–13,8% diện tích ảnh và **16,5% xe nhỏ test**). | Train: tô xám vùng ignore & bỏ GT ≥ 50% trong vùng (D7). Eval: bỏ detection ≥ 50% trong vùng & đánh dấu GT ≥ 50% là ignore (D6) — được cài đặt thống nhất trong `src/evaluation/ignore.py`. |
| **4. Che khuất động & Box Amodal** | Chủ yếu là che khuất tĩnh; hiếm khi có nhãn mức che / nguồn che chi tiết. | Xe bị che liên tục theo quỹ đạo bởi cả **xe khác** (`status=0`) lẫn **cột/cây/lan can** (`status=-1`), và GT box là **amodal** (bao cả phần bị che). | Lưu metadata `occlusion_ratio` và `occlusion_source` trong `DetectionTarget`, báo cáo AP riêng cho `none` / `partial` / `heavy` và `vehicle` vs `background` (Quyết định D5). |
| **5. Phối cảnh cố định (Fixed Camera Perspective)** | Vật thể nhỏ có thể ở bất kỳ đâu trong ảnh. | Camera đặt cao nên **74% box ở dải `cy < 100 px` là xe nhỏ**, còn xe cắt biên tập trung ở mép dưới (`cy > 400 px`). | Mở ra hướng cải tiến đặc thù cho giao thông (ROI zoom / tiling vùng xa `cy < 150 px`, perspective-aware loss/anchors) mà ảnh tổng quát không khai thác được. |
| **6. Thống kê & Độ tin cậy (Independence Assumption)** | Có thể coi từng ảnh là mẫu độc lập. | Các frame trong cùng 1 video tương quan mạnh; 10 video đông xe chiếm 46% box test và 63% xe nhỏ test. | Ngoài mAP gộp toàn tập, lưu `video_id` trên mỗi sample để hỗ trợ tính trung bình theo video và **bootstrap confidence interval theo đơn vị video**. |
| **7. Từ Detection sang Counting & Control** | Chỉ cần dự đoán box từng ảnh độc lập. | Đếm xe cần chuỗi frame liên tục + liên kết ID (`target_id`) qua thời gian (tracker), tách bạch **số xe trong frame** với **lưu lượng qua vạch** và **hàng chờ đang dừng**. | Tách rõ `BaseDetectorAdapter.predict()` (chuẩn đầu ra cho mọi detector) và `DetectorPredictor.predict_sequence()` để bước tracking/counting ở Phase 6 cắm thẳng vào mà không phụ thuộc họ detector. |

---

## 4. Kiến trúc khung code đa mô hình (`src/`)

Khung code được chắt lọc từ:
- **Pipeline end-to-end chuẩn mực** (từ repo `FCOS from scratch`): `ResumableBatchSampler`, `batch_images`, atomic checkpointing, `validation_pending`, AMP + GradScaler overflow skip, đo timing 50 iteration đầu, `EarlyStopping`, `TrainingHistory` JSONL.
- **Tách lớp hướng thử nghiệm đa model** (từ repo `DAOD-Duccuong`): dataclass config chia theo trách nhiệm, `BaseDetectorAdapter` ẩn chi tiết riêng của từng kiến trúc, `WarmupCosineLR`, `bootstrap.py`, `observability.py`, bảo toàn trạng thái mode + RNG khi đánh giá.
- **Quy chuẩn repo & Git** (từ repo `Dining-Assistant`): `src/` package (`tool.uv.package = false`), `CONTRIBUTING.md`, `tests/` với `pytest` & `ruff`.

```text
ExperimentConfig (YAML + CLI overrides)
        │
        ├──► DATASET_REGISTRY.build(config) ──► (train_loader, val_loader, test_loader)
        │         └─ Canonical batch: images [3, H, W] in [0, 1], targets (xyxy, 0..C-1, metadata)
        │
        ├──► MODEL_REGISTRY.build(config)   ──► BaseDetectorAdapter (FasterRCNN | FCOS | DETR | YOLO | Dummy)
        │         ├─ compute_loss(images, targets) -> TrainStepOutput(total_loss, losses)
        │         ├─ predict(images)               -> list[DetectionPrediction(boxes, scores, labels)]
        │         └─ get_param_groups(opt_cfg)     -> param groups (hỗ trợ differential backbone_lr)
        │
        ├──► Trainer (src/training/trainer.py)
        │         └─ AMP + overflow skip, grad clip, WarmupCosineLR, first-50 timing,
        │            atomic checkpointing + resume, EarlyStopping, JSONL history
        │
        ├──► DetectionEvaluator (src/evaluation/metrics.py)
        │         └─ COCO mAP + pure-PyTorch fallback, D6 ignore filter,
        │            per-class AP, COCO/DETRAC size bins, occlusion subgroup breakdown
        │
        └──► benchmark_detector (src/evaluation/benchmark.py)
                  └─ Params, Model MB, Latency (mean/std/p50/p95), FPS, Peak VRAM
```

### Cách thêm 1 model mới hoặc biến thể cải tiến (ví dụ cho Phase 5 Ablation)

1. Đặt kiến trúc mạng trong `src/models/`. Tạo detector trong `src/detectors/local/<ten_model>.py`, kế thừa `BaseDetectorAdapter` và gắn `@register_detector("<ten_model>")`.
2. Import detector trong `src/detectors/__init__.py` để tự động đăng ký vào `MODEL_REGISTRY`. Assignment/loss đặt trong `src/training/<ten_model>/`, decode/postprocess trong `src/inference/<ten_model>/`, ops dùng chung trong `src/ops/`.
3. Tạo file cấu hình mới `configs/experiments/<ten_thi_nghiem>.yaml` với `model.architecture: <ten_model>`.
4. Chạy thẳng qua CLI chung — **không cần sửa bất kỳ dòng nào trong `Trainer`, `DetectionEvaluator` hay `benchmark.py`**:
   ```bash
   uv run python -m src.cli.train --config configs/experiments/<ten_thi_nghiem>.yaml
   uv run python -m src.cli.benchmark --configs configs/experiments/*.yaml
   ```
