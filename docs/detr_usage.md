# DETR tự triển khai

DETR (Carion et al., 2020, *End-to-End Object Detection with Transformers*) là
kiến trúc thứ ba trong proposal. Mô hình dùng ResNet-50 (C5), Transformer
encoder–decoder và 100 object query, dự đoán trực tiếp một tập box. Khi train,
Hungarian matching gán mỗi GT cho đúng một query, nên khi suy luận không cần
anchor hay NMS.

Triển khai cuối là bản tự viết. Adapter Hugging Face trong
`src/detectors/reference/detr_hf.py` chỉ giữ làm tham chiếu và dùng chung tiền xử lý
cũng như decode với bản tự viết.

## Vị trí code

Cấu trúc theo cùng convention với FCOS và RetinaNet.

| Vị trí | Tác dụng |
| --- | --- |
| `src/models/backbones/resnet50.py` | ResNet-50 dùng chung; `dilate_last_stage=True` cho biến thể DC5 (C5 ở stride 16) |
| `src/models/detr/` | `DETR`: input projection, positional encoding sine 2D, encoder/decoder, class head và box head. Chỉ chứa kiến trúc |
| `src/ops/boxes.py` | Đổi box `xyxy` ↔ `cxcywh`, chuẩn hóa theo kích thước ảnh, GIoU từng cặp |
| `src/ops/losses.py` | GIoU loss cho box XYXY (dùng chung với RetinaNet) |
| `src/training/detr/matcher.py` | `HungarianMatcher`: cost class + L1 + GIoU, giải bằng SciPy |
| `src/training/detr/loss.py` | `DETRLoss`: cross-entropy (no-object weight 0,1), L1, GIoU cho decoder cuối và các tầng phụ |
| `src/inference/detr/postprocess.py` | `DETRPostProcessor`: softmax (DETR gốc) hoặc sigmoid top-k (Deformable/RT-DETR), đổi box về pixel ảnh gốc |
| `src/data/collate.py` | `batch_images_with_mask`: pad batch và tạo `pixel_mask` cho vùng ảnh thật |
| `src/detectors/local/detr_common.py` | Tên biến thể local, tiền xử lý (`Resize` + `Normalize` dùng chung) |
| `src/detectors/local/resnet.py` | `ResNetBackboneDetector`: đóng băng stage/BatchNorm dùng chung với FCOS và RetinaNet |
| `src/detectors/local/detr.py` | `DETRDetector` và hàm registry `detr` (biến thể local → bản tự viết, còn lại → Hugging Face) |

## Thiết kế mặc định (theo paper)

| Thành phần | Mặc định | Khóa config |
| --- | --- | --- |
| Biến thể | `resnet50` (C5 stride 32) hoặc `resnet50_dc5` | `model.variant` |
| Transformer | 6 encoder, 6 decoder, d=256, 8 head, FFN 2048, dropout 0,1, 100 query | `model.extra.{encoder_layers, decoder_layers, hidden_dim, num_heads, feedforward_dim, dropout, num_queries}` |
| Auxiliary loss | Bật, áp dụng cho mọi tầng decoder trước tầng cuối | `model.extra.aux_loss` |
| Matching cost | class 1, L1 5, GIoU 2 | `model.extra.matcher_{class,l1,giou}_weight` |
| Loss | CE với no-object weight 0,1; L1 ×5; GIoU ×2; box loss chia cho số GT trong batch | `model.extra.{no_object_weight, l1_loss_weight, giou_loss_weight}` |
| Backbone | ImageNet V1 tùy chọn; train layer2–4 (đóng băng conv1, layer1); BatchNorm đóng băng | `model.pretrained_backbone`, `model.trainable_backbone_layers` (mặc định 3), `model.extra.freeze_backbone_bn` (mặc định `true`) |
| Đầu vào | Resize giữ tỉ lệ theo `min_size`/`max_size`, Normalize ImageNet, pad bội 32 kèm `pixel_mask` | `model.min_size`, `model.max_size` |
| Suy luận | Softmax, bỏ lớp no-object, lọc theo score, không NMS, tối đa 100 box | `model.score_thresh`, `model.detections_per_img` |

Recipe train trong `configs/experiments/detr_r50.yaml`: AdamW với LR `1e-4`
(backbone `1e-5`), weight decay `1e-4`, grad clip 0,1, warmup cosine, 20.000
iteration, batch 4, AMP. DETR cần optimizer và lịch riêng, không dùng recipe SGD
của FCOS/RetinaNet.

### Khác biệt có chủ đích so với bản gốc

- Không dùng random multi-scale resize hay random crop, theo quy ước augment của
  repo trong `src/data/transform.py`. Ảnh được resize cố định theo `min_size`/`max_size`.
- Train theo số iteration với early stopping trên mAP validation, không theo
  500 epoch như paper.
- Đóng băng BatchNorm bằng cách tắt gradient và giữ `eval()`, tương đương
  `FrozenBatchNorm2d` của bản gốc.

## Train

```bash
# Chạy thử với dữ liệu giả (model nhỏ)
uv run python -m src.cli.train \
  --config configs/experiments/detr_r50.yaml \
  --override data.dataset=dummy --override data.image_size='[64,96]' \
  --override model.pretrained_backbone=false --override loader.num_workers=0 \
  --override model.extra.encoder_layers=1 --override model.extra.decoder_layers=2 \
  --max-iterations 4

# UA-DETRAC / SOICT
uv run python -m src.cli.train --config configs/experiments/detr_r50.yaml \
  --override data.root=/path/to/ua-detrac-orig
uv run python -m src.cli.train --config configs/experiments/detr_r50_soict.yaml \
  --override data.root=/path/to/soict-hackathon-coco

# Biến thể DC5
uv run python -m src.cli.train --config configs/experiments/detr_r50.yaml \
  --override model.variant=resnet50_dc5
```

Cần `scipy` (đã có trong `pyproject.toml`; chạy `uv sync` nếu môi trường cũ chưa có).
Config SOICT giữ nguyên model và recipe của bản UA-DETRAC, chỉ đổi phần dữ liệu
theo config SOICT của RetinaNet. Recipe này chưa được tune cho SOICT.

## Notebook Kaggle

```bash
uv run python scripts/build_kaggle_notebook.py --model detr   # hoặc --model all
```

Kết quả là `notebooks/train_detr_kaggle.ipynb`, chạy giống notebook FCOS và RetinaNet
(xem `docs/retinanet_usage.md`). `SETTINGS` khác hai notebook kia ở LR `1e-4` và
lịch 20.000 iteration (val/checkpoint mỗi 2.000), lấy theo `detr_r50.yaml`.
Augment và các thiết lập còn lại dùng chung mặc định của notebook.

## Trạng thái kiểm chứng

- Refactor ngày 2026-12-16 không đổi hành vi. Trên cùng input và seed, khởi tạo,
  tham số bị đóng băng, loss và prediction khớp với bản trước refactor.
  Gradient lệch tương đối tối đa 2,6e-6 do GIoU loss chuyển từ Torchvision sang
  `src/ops/losses.py`. State_dict giữ nguyên, nên checkpoint cũ vẫn nạp được.
- Lượt baseline trên UA-DETRAC thật (lab2) dừng sớm ở bước 12.000 với mAP
  validation 0,0103%. Nguyên nhân query chụm về cùng vị trí chưa được xác định
  (xem `docs/HANDOFF.md`, nhật ký 2026-12-07).
- Notebook Kaggle DETR mới chạy thử trên CPU với dữ liệu giả, chưa train trên Kaggle.
