# Faster R-CNN tự triển khai

Faster R-CNN (Ren et al., 2015) là kiến trúc hai giai đoạn dựa trên anchor trong proposal.
Bản này dùng ResNet-50 với FPN trên P2–P6 (Lin et al., 2017). RPN đề xuất vùng trên mọi
tầng, RoIAlign lấy đặc trưng 7×7 từ P2–P5, rồi box head hai lớp FC phân loại và tinh chỉnh box.

Code gốc do người phụ trách Faster R-CNN viết. Ngày 2026-12-16 code được chuyển vào codebase
theo convention của FCOS, RetinaNet và DETR. Adapter Torchvision trong
`src/detectors/reference/faster_rcnn.py` chỉ giữ làm tham chiếu.

## Vị trí code

| Vị trí | Tác dụng |
| --- | --- |
| `src/models/backbones/resnet50.py` | ResNet-50 dùng chung. `norm_layer` chọn GroupNorm cho biến thể train từ đầu; `return_c2=True` trả thêm C2 cho P2 |
| `src/models/faster_rcnn/` | `FasterRCNN` (FPN P2–P6), `RPNHead`, `RoIHead` và `pool_rois` (RoIAlign đa tầng). Chỉ chứa kiến trúc |
| `src/ops/anchors.py` | `AnchorGenerator` và `BoxCoder` dùng chung với RetinaNet |
| `src/ops/boxes.py` | `box_iou`, `clip_boxes_to_image`, `usable_boxes` |
| `src/training/faster_rcnn/box_sampling.py` | `match_boxes`, `sample_boxes`, `RoISampler` (thêm GT vào proposal, lấy mẫu 512 RoI) |
| `src/training/faster_rcnn/loss.py` | `RPNLoss` (BCE + smooth L1) và `RoIBoxLoss` (cross-entropy + smooth L1) |
| `src/inference/faster_rcnn/proposals.py` | `ProposalGenerator`: top-k theo tầng, decode, clip, NMS. Dùng cả khi train và khi suy luận |
| `src/inference/faster_rcnn/postprocess.py` | `FasterRCNNPostProcessor`: softmax, decode theo lớp, lọc score, NMS theo lớp, đổi box về ảnh gốc |
| `src/detectors/local/variants.py` | Tên biến thể local và `is_local_detector`, dùng cho predictor và lệnh resume |
| `src/detectors/local/resnet.py` | `ResNetFPNDetector`: resize/normalize/pad, đóng băng stage và BatchNorm dùng chung |
| `src/detectors/local/faster_rcnn.py` | `FasterRCNNDetector` và hàm registry `faster_rcnn` (biến thể local → bản tự viết, còn lại → Torchvision) |

## Biến thể

| `model.variant` | Backbone | Ghi chú |
| --- | --- | --- |
| `resnet50_fpn_local` | ResNet-50 BatchNorm | ImageNet V1 tùy chọn qua `model.pretrained_backbone`. Đóng băng stage qua `model.trainable_backbone_layers` và BN qua `model.extra.freeze_backbone_bn` |
| `resnet50_fpn_gn_scratch` | ResNet-50 GroupNorm(32) | Khởi tạo ngẫu nhiên, train toàn bộ backbone. Không nhận `pretrained_backbone` hay `trainable_backbone_layers` khác 5 |

Cả hai biến thể không nhận `model.pretrained` hay `model.weights`, vì không có
checkpoint detector có sẵn.

## Thiết kế

| Thành phần | Giá trị | Khóa config |
| --- | --- | --- |
| Anchor | 1 kích thước mỗi tầng P2–P6 × 3 tỉ lệ (0,5; 1; 2). `standard`: 32–512, `small`: 24–384 | `model.extra.anchor_preset` |
| RPN | Dương nếu IoU ≥ 0,7, nền nếu < 0,3; anchor tốt nhất của mỗi GT cũng dương. 256 mẫu mỗi ảnh, tối đa 50% dương. BCE + smooth L1 β=1/9; anchor có tâm nằm trong vùng pad bị bỏ | — |
| Proposal | Mỗi tầng giữ top 2.000 (train) / 1.000 (suy luận), bỏ box cạnh < 1 px, NMS 0,7 giữa các tầng, giữ 2.000 / 1.000 | — |
| RoI | Thêm GT vào proposal, 512 mẫu mỗi ảnh, 25% dương (IoU ≥ 0,5). Chọn tầng theo `4 + log2(√(wh)/224)`, giới hạn trong P2–P5 | — |
| Box head | 2 FC 1024, classifier `num_classes + 1` (lớp 0 là nền), regression theo lớp, trọng số coder (10, 10, 5, 5) | — |
| Suy luận | Softmax, lọc score, NMS theo lớp, tối đa 100 box | `model.score_thresh`, `model.nms_thresh`, `model.detections_per_img` |
| Đầu vào | Resize giữ tỉ lệ theo `min_size`/`max_size`, Normalize ImageNet, pad theo batch | `model.min_size`, `model.max_size` |

RPN và các ngưỡng trên được định nghĩa trong code theo paper, chưa đưa ra config.
NMS ở bước proposal và postprocess dùng `torchvision.ops.batched_nms`, vì RPN chạy NMS
trên hàng nghìn box mỗi ảnh ở mỗi bước. NMS thuần PyTorch trong `src/ops` quá chậm cho việc này.

## Config

| File | Dữ liệu | Đầu vào | Lịch train |
| --- | --- | --- | --- |
| `configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml` | UA-DETRAC, train stride 5 | 540×960 | 36.000 iteration, val/checkpoint mỗi 3.000, warmup 1.000 |
| `configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml` | SOICT | 720×1280 | 24.000 iteration, val/checkpoint mỗi 2.000, warmup 500 |

Hai config dùng `resnet50_fpn_local` với ImageNet V1, train 3 stage cuối, đóng băng BN,
anchor `standard`, NMS 0,6, SGD LR 0,005, batch 4, AMP và warmup cosine. Các giá trị lấy
nguyên từ config của người phụ trách, chưa tune trong repo.

## Train

```bash
# Chạy thử với dữ liệu giả
uv run python -m src.cli.train \
  --config configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml \
  --override data.dataset=dummy --override data.image_size='[128,224]' \
  --override model.pretrained_backbone=false --override loader.num_workers=0 \
  --max-iterations 4

# UA-DETRAC / SOICT
uv run python -m src.cli.train \
  --config configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml \
  --override data.root=/path/to/ua-detrac-orig
uv run python -m src.cli.train \
  --config configs/experiments/faster_rcnn_r50_fpn_imagenet_soict.yaml \
  --override data.root=/path/to/soict-hackathon-coco

# Biến thể train từ đầu với GroupNorm
uv run python -m src.cli.train \
  --config configs/experiments/faster_rcnn_r50_fpn_imagenet_ua_detrac.yaml \
  --override model.variant=resnet50_fpn_gn_scratch --override model.pretrained_backbone=false \
  --override model.trainable_backbone_layers=5 --override model.extra.freeze_backbone_bn=false
```

`FasterRCNNDetector.propose(images)` trả proposal của RPN theo tọa độ ảnh gốc,
dùng được để đo recall của proposal khi phân tích lỗi xe nhỏ.

## Notebook Kaggle

```bash
uv run python scripts/build_kaggle_notebook.py --model faster_rcnn   # hoặc --model all
```

Kết quả là `notebooks/train_faster_rcnn_kaggle.ipynb`, chạy giống notebook FCOS và RetinaNet
(xem `docs/retinanet_usage.md`). `SETTINGS` để `max_iterations`, `validation_interval`,
`checkpoint_interval` và `warmup_iters` là `None`, nên lấy theo YAML của dataset đang chọn
(UA-DETRAC 36.000/3.000/1.000, SOICT 24.000/2.000/500). LR 0,005.

Để `train_stride`, `val_stride` và `test_stride` là `None` để notebook tự chọn
stride 5/10/10 cho UA-DETRAC và 1/1/1 cho SOICT. Có thể ghi đè từng stride trong `SETTINGS`.

## Trạng thái kiểm chứng

- Việc chuyển code không đổi hành vi. Kiểm tra trên cùng input và seed cho ba cấu hình:
  `resnet50_fpn_local` train 3 stage, `resnet50_fpn_local` train 5 stage với anchor `small`,
  và `resnet50_fpn_gn_scratch`. Khởi tạo, `requires_grad`, chế độ norm và loss khớp với bản gốc.
  Gradient lệch tương đối tối đa 4,1e-6; box prediction và proposal lệch tối đa 6e-5 px.
  Tên khóa state_dict giữ nguyên (`network.backbone`, `network.lateral`, `network.pyramid`,
  `network.rpn`, `network.roi_head`), nên weight đã train bằng bản gốc vẫn nạp được.
- Chỉ kiểm tra trên CPU với dữ liệu giả. Chưa train trên dữ liệu thật trong repo này.
