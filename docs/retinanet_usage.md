# RetinaNet tự triển khai

RetinaNet (Lin et al., 2017, *Focal Loss for Dense Object Detection*) dùng chung
ResNet50 và FPN P3–P7 với FCOS, chỉ khác ở head và cách gán nhãn: RetinaNet
dựa trên anchor (9 anchor mỗi vị trí, gán theo IoU), còn FCOS không dùng anchor
(gán theo điểm). Vì vậy, khi giữ cùng backbone, recipe và ngân sách train, so
sánh hai mô hình cho thấy tác động của **anchor-based và anchor-free**.

RetinaNet là **baseline bổ sung** ngoài bốn kiến trúc trong proposal (người dùng
xác nhận ngày 2026-12-07). Không dùng detector, anchor generator, matcher,
loss hoặc NMS dựng sẵn của Torchvision; Torchvision chỉ được dùng làm tham chiếu
trong `tests/test_retinanet_reference.py`.

## Vị trí code

| Vị trí | Tác dụng |
| --- | --- |
| `src/models/backbones/` | ResNet50 và FPN P3–P7 dùng chung với FCOS (P6 lấy từ C5 như paper) |
| `src/models/retinanet/` | `RetinaNetHead` (2 subnet, mỗi subnet 4×conv3×3+ReLU, không norm) và `RetinaNet` |
| `src/ops/anchors.py` | `AnchorGenerator` (kích thước theo octave, aspect ratio) và `BoxCoder` (dx, dy, dw, dh) |
| `src/ops/losses.py` | Sigmoid focal loss (dùng chung với FCOS) và GIoU loss cho box XYXY |
| `src/training/retinanet/` | Gán anchor theo IoU và loss focal + box |
| `src/inference/retinanet/postprocess.py` | Lọc score, top-k theo level, decode, clip, NMS theo lớp |
| `src/detectors/local/retinanet.py` | `RetinaNetDetector` (`@register_detector("retinanet")`) |
| `src/detectors/local/resnet.py` | Base dùng chung với FCOS: resize/normalize/pad theo batch |
| `src/detectors/local/resnet.py` | Base dùng chung với FCOS và DETR: đóng băng stage và BatchNorm của ResNet50 |

## Thiết kế mặc định (theo paper)

| Thành phần | Mặc định | Khóa config (`model.extra`) |
| --- | --- | --- |
| Anchor | Kích thước cơ sở 32→512 trên P3–P7, 3 scale/octave (2^0, 2^1/3, 2^2/3), ratio {0.5, 1, 2}: 9 anchor | `anchor_base_sizes`, `anchor_scales_per_octave`, `anchor_aspect_ratios` |
| Box coding | (dx, dy, dw, dh), trọng số (1, 1, 1, 1), clamp log-scale tại log(1000/16) | `box_coder_weights` |
| Gán nhãn | IoU ≥ 0,5 là foreground, < 0,4 là background, ở giữa bị bỏ qua; có low-quality match | `fg_iou_thresh`, `bg_iou_thresh`, `allow_low_quality_matches` |
| Classification | Sigmoid focal loss α=0,25, γ=2, bias khởi tạo theo prior π=0,01 | `focal_alpha`, `focal_gamma`, `prior_probability` |
| Box loss | Smooth L1, β=1/9 (đổi được sang `l1` hoặc `giou`) | `box_loss`, `smooth_l1_beta` |
| Chuẩn hóa loss | Chia cho tổng số anchor positive trong batch (giống FCOS của repo) | — |
| Postprocess | score > 0,05, top-1000 mỗi level, NMS 0,5 theo lớp, giữ 100 box | `model.score_thresh`, `model.nms_thresh`, `topk_candidates`, `model.detections_per_img` |

Recipe train (optimizer, scheduler, 15k iteration, batch 4, augment, freeze
stage/BN, ImageNet cho backbone trong notebook) **giữ y như FCOS** để so sánh có
kiểm soát. Anchor nhỏ hơn cho xe nhỏ chưa đưa vào baseline; đây là ứng viên cho
thí nghiệm cải tiến sau khi có phân tích lỗi.

### Khác biệt có chủ đích so với Torchvision

- Stride anchor dùng giá trị danh nghĩa 8/16/32/64/128. Torchvision suy stride
  bằng `image_size // feature_size`, nên P6/P7 lệch khi ảnh pad không chia hết
  cho 128 (ví dụ 544×960 cho stride dọc P6 là 60).
- Loss chia cho tổng positive cả batch; Torchvision chia theo từng ảnh rồi lấy
  trung bình. Với batch 1, hai cách cho cùng giá trị.
- Smooth L1 mặc định β=1/9 theo Detectron (bản triển khai gốc của paper); smooth L1 của
  Torchvision 0.29 dùng β=1.0 (mặc định của Torchvision là L1).
- Postprocess bỏ box có diện tích 0 sau khi clip (anchor nằm trọn trong vùng pad).
- Một GT không chồng lên anchor nào (IoU = 0) không kéo các anchor IoU 0 thành positive.

## Train

```bash
# Chạy thử với dữ liệu giả
uv run python -m src.cli.train \
  --config configs/experiments/retinanet_r50_fpn.yaml \
  --override data.dataset=dummy --override data.image_size='[64,96]' \
  --override model.pretrained_backbone=false --override loader.num_workers=0 \
  --max-iterations 4

# UA-DETRAC / SOICT
uv run python -m src.cli.train --config configs/experiments/retinanet_r50_fpn.yaml \
  --override data.root=/path/to/ua-detrac-orig
uv run python -m src.cli.train --config configs/experiments/retinanet_r50_fpn_soict.yaml \
  --override data.root=/path/to/soict-hackathon-coco
```

## Notebook Kaggle

```bash
uv run python scripts/build_kaggle_notebook.py --model retinanet   # hoặc --model all
```

Kết quả: `notebooks/train_retinanet_kaggle.ipynb`, notebook standalone (nhúng
`src/` và config, không cần git clone). Cách chạy giống notebook FCOS:

1. Add dataset `bratjay/ua-detrac-orig` và/hoặc `phamduccuong05/soict-hackathon-coco`.
2. Bật GPU và Internet (tải ImageNet V1 cho ResNet50, cài `pycocotools` nếu thiếu).
3. Trong `SETTINGS`: `dataset = "ua_detrac"` hoặc `"soict"`; với SOICT đặt
   `train_stride`/`val_stride`/`test_stride` = 1. Lần đầu nên bật `smoke_test = True`.
4. Run All. Resume giữa các phiên bằng `SETTINGS["resume"]` trỏ tới `last_checkpoint.pth`.

Hai lần train (UA-DETRAC và SOICT) dùng cùng một file notebook, chỉ đổi `SETTINGS`.
Đổi `output_dir` nếu chạy hai dataset trong cùng một phiên Kaggle để không ghi đè.

## Trạng thái kiểm chứng

Mới kiểm chứng bằng CPU và dữ liệu giả tại local (xem `docs/HANDOFF.md`).
Chưa chạy dữ liệu thật, GPU/AMP hoặc đánh giá hội tụ.
