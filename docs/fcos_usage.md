# FCOS from scratch

FCOS dùng ResNet50, FPN, head, target assignment, loss và postprocess từ code
standalone của người dùng, điều chỉnh theo contracts của project. Không dùng
detector hoặc NMS dựng sẵn của Torchvision. `FCOSDetector` trong `src/detectors/local/fcos.py`
gọi trực tiếp kiến trúc `FCOS` để nối với trainer/evaluator dùng chung.

## Vị trí code

| Vị trí | Tác dụng |
| --- | --- |
| `src/models/fcos/` | Head FCOS và forward trả dự đoán thô |
| `src/models/backbones/` | ResNet50 và FPN, dùng chung với RetinaNet |
| `src/training/fcos/` | Target assignment và loss FCOS |
| `src/inference/fcos/postprocess.py` | Decode, lọc score/top-k, clip và trả tọa độ ảnh gốc |
| `src/detectors/` | Interface chung, registry và ghép các bước train/predict |
| `src/ops/boxes.py` | IoU, NMS và NMS theo lớp |
| `src/ops/points.py` | Point grids, khoảng cách l/t/r/b và centerness |
| `src/data/transform.py` | Resize ảnh/box/ignore, Normalize và các transform khác |

Import factory từ `src.detectors`: `from src.detectors import build_detector`.
Import kiến trúc riêng vẫn là `from src.models.fcos import FCOS`.

## Train UA-DETRAC

Chạy từ thư mục gốc repo, sau khi cài dependencies trong nhóm `train`:

```bash
uv run python -m src.cli.train \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --override data.root=/path/to/ua-detrac-orig
```

`data.root` là folder tổng chứa các thư mục lồng của bản Kaggle; giữ nguyên
cách truyền root trong [hướng dẫn UA-DETRAC](ua_detrac_usage.md).
Có thể thêm `--max-iterations 20` và `--output-dir outputs/fcos_first_run`
để chạy thử ngắn trước khi train dài. Trainer vẫn validation ở bước cuối.

Trong notebook Kaggle, sau khi thêm repo vào `sys.path` và chuyển working
directory về repo, có thể gọi cùng entrypoint:

```python
from src.cli.train import main

main([
    "--config", "configs/experiments/fcos_r50_fpn.yaml",
    "--override", "data.root=/kaggle/input/ua-detrac-orig",
    "--max-iterations", "20",
])
```

Đổi đường dẫn Kaggle cho đúng folder tổng đang được mount trong notebook.

## Luồng train

1. Dataset trả ảnh RGB `[0, 1]`, box XYXY và nhãn `0..3`.
2. `Trainer.train_one_step()` gọi `FCOSDetector.compute_loss()`.
3. `FCOSDetector` áp dụng `Resize(min_size, max_size)` và `Normalize()` từ
   `data/transform.py`, sau đó `batch_images` padding đáy/phải đến bội số 32.
   Với cấu hình `min_size: 540, max_size: 960`, ảnh UA-DETRAC gốc `960×540` giữ
   nguyên kích thước (`scale = 1.0`), còn ảnh ngoài lớn hơn hoặc nhỏ hơn sẽ được
   resize giữ tỉ lệ rồi quy đổi tọa độ box về ảnh gốc khi `predict()`.
4. FCOS trả raw predictions và features P3-P7.
5. `TargetAssigner` chọn box hợp lệ có diện tích nhỏ nhất cho mỗi điểm,
   áp dụng regression ranges và center sampling nếu radius lớn hơn 0.
6. `FCOSLoss` trả focal classification, GIoU có trọng số centerness và BCE centerness.
7. Trainer cộng ba loss, backward, cập nhật optimizer/scheduler và lưu checkpoint.

Trong target nội bộ, `1..C` là foreground, `0` background, `-1` padding.
Target gốc và nhãn đầu ra của project vẫn là `0..C-1`. Ảnh không có box vẫn
tính classification loss; regression/centerness bằng 0 và vẫn backward được.
Masking ignore D7 do Dataset xử lý trước khi vào model; không áp dụng lại quy tắc
VOC difficult objects từ code nguồn. Validation/test tiếp tục dùng evaluator D6.

## Cấu hình

`configs/experiments/fcos_r50_fpn.yaml` mặc định khởi tạo ngẫu nhiên toàn bộ model:

- `pretrained: false`: không có detector pretrained trong triển khai này.
- `pretrained_backbone: false`: đổi thành `true` nếu muốn nạp ImageNet V1 cho
  ResNet50 tự viết. Lựa chọn này có thể tải weights nếu máy chưa cache.
- `trainable_backbone_layers: null`: train toàn bộ backbone. Giá trị `0..5`
  chọn số stage cuối được train; stage bị freeze giữ nguyên thống kê BatchNorm.
- `extra.focal_alpha`, `extra.focal_gamma`: tham số focal loss.
- `extra.center_sampling_radius`: `0` để tắt, mặc định YAML là `1.5`.
- `extra.prior_probability`: xác suất foreground ban đầu của head.

AMP, gradient clipping, learning rate, lịch validation và checkpoint dùng config
`training` hiện có. FCOS không cần trainer riêng; loss chuẩn hóa trong batch hiện tại.

`build_training()` nối dataset, detector và evaluator vào `Trainer`.
Trainer gọi `build_optimizer()` một lần để tạo SGD hoặc AdamW, hỗ trợ
`backbone_lr` riêng; scheduler được cập nhật sau mỗi optimizer step thành công.
CUDA AMP bỏ qua optimizer/scheduler step khi gradient overflow.

## Theo dõi quá trình train

Trong `output_dir`, mỗi lần train tạo:

| File | Nội dung |
| --- | --- |
| `logs/train_*.log` | Cùng nội dung in ra console: loss, LR, validation, checkpoint và early stopping |
| `training_history.jsonl` | Loss từng thành phần, tổng loss, LR và metric validation theo iteration |
| `training_curves.png` | Biểu đồ loss, LR và mAP/AR validation, tự xuất khi train kết thúc |
| `validation_metrics.json` | Kết quả validation gần nhất, gồm per-class và các nhóm kích thước/che khuất |
| `training_timing.json` | Thời gian các iteration đầu, không gồm validation/checkpoint/logging |
| `resolved_config.json` | Toàn bộ cấu hình thực tế sau override |
| `run_summary.json` | Iteration cuối, lý do dừng, best metric và loss trung bình trong lượt chạy |

Các phần của `training_monitor.py` ở code FCOS gốc được tích hợp vào
`src/training/monitor.py`: `EarlyStopping`, `TrainingHistory`, `plot_loss_history`.
Không cần gọi monitor riêng. Log được in ở bước đầu và mỗi
`training.logging.log_interval`; lịch validation/checkpoint cấu hình độc lập.
Đặt `training.logging.plot_file: null` để tắt biểu đồ. `history_file: null`
tắt ghi JSONL và xuất biểu đồ tự động; `log_interval: 0` tắt log train định kỳ,
vẫn giữ bản ghi loss ở bước cuối.

Có thể xuất lại biểu đồ từ history đang có, kể cả khi lần train bị ngắt:

```python
from src.training import plot_loss_history

figure = plot_loss_history(
    "outputs/exp02_fcos_r50_fpn/training_history.jsonl",
    output_path="outputs/exp02_fcos_r50_fpn/training_curves.png",
)
```

## Validation và inference

`predict()` decode l/t/r/b thành XYXY, bỏ điểm padding, kết hợp score bằng
`sqrt(class_probability * centerness_probability)`, lấy top-k mỗi level,
clip box theo ảnh, rồi NMS riêng từng lớp và trả box về kích thước ảnh gốc.

`score_thresh`, `nms_thresh`, `detections_per_img`, `extra.topk_candidates` và
`extra.min_box_size` điều khiển các bước này. Có thể ghi đè ngưỡng score khi gọi
`predict(images, score_thresh=...)` mà không sửa cấu hình model.

Evaluate cả validation hoặc official test:

```bash
uv run --group train python -m src.cli.evaluate \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --override data.root=/path/to/ua-detrac-orig \
  --weights outputs/exp02_fcos_r50_fpn/checkpoints/best_weights.pth \
  --split test
```

Mặc định lưu `eval_test.json` và `eval_test.report.txt` trong `output_dir`;
`--output path/to/metrics.json` đổi vị trí lưu. JSON gồm cấu hình, weights,
split, ngưỡng score, mAP/AR, per-class và subgroup. `backend: coco` yêu cầu
`pycocotools` để dùng COCOeval chính thức; `auto` dùng COCOeval khi đã cài thư viện.
`simple` là scorer dự phòng, không thay thế COCOeval trong báo cáo chuẩn COCO.
Key `mar_100` giữ tên cũ để tương thích, nhưng tính ở giới hạn
`evaluation.max_detections` thực tế; JSON và báo cáo ghi rõ giới hạn này.

Inference ảnh hoặc folder frame đã tách từ video:

```bash
uv run --group train python -m src.cli.infer \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --weights outputs/exp02_fcos_r50_fpn/checkpoints/best_weights.pth \
  --input path/to/video_frames --output outputs/fcos_frames \
  --batch-size 4 --score-thresh 0.3
```

CLI đọc từng batch, giữ thứ tự tên file và lưu ảnh đã vẽ box với tên gốc.
Với ảnh đơn, truyền file ảnh ở cả `--input` và `--output` (hai path khác nhau).
Weights có thể là file plain weights hoặc full checkpoint; nạp weights local
không tải lại ImageNet. CLI hiện nhận ảnh/folder frame, chưa đọc trực tiếp file video.

## Resume

```bash
uv run python -m src.cli.train \
  --config configs/experiments/fcos_r50_fpn.yaml \
  --override data.root=/path/to/ua-detrac-orig \
  --resume outputs/exp02_fcos_r50_fpn/checkpoints/last_checkpoint.pth
```

`last_checkpoint.pth` lưu model, optimizer, scheduler, GradScaler, sampler,
early stopping, iteration, best metric, validation đang chờ và trạng thái RNG
của Python/NumPy/PyTorch/CUDA cùng generator của DataLoader.
Checkpoint được ghi atomic; `best_weights.pth` chọn theo metric validation,
`final_weights.pth` lưu lúc kết thúc. Checkpoint cũ chưa có RNG vẫn nạp được.

Resume dùng cùng cấu hình train; `--max-iterations` là mốc iteration tuyệt đối.
Scheduler được khôi phục từ checkpoint và giữ lịch đã lưu, không tự tạo lại
lịch khi đổi mốc dừng. Test CPU với `num_workers=0` xác nhận resume cho cùng
tham số cuối như chạy liên tục khi có augmentation ngẫu nhiên và dropout.
Với nhiều worker, thứ tự batch được khôi phục, nhưng RNG trong worker và dữ liệu
đã prefetch không được lưu nên không bảo đảm augmentation giống từng bit.

## Kiểm chứng

Test local dùng tensor và JPEG/XML mẫu: target assignment, empty targets,
padding, loss/backward, normalize, decode/NMS, trainer, validation và
checkpoint/resume. Dữ liệu UA-DETRAC thật và CUDA AMP cần người dùng chạy trên
Kaggle/server; chưa có kết quả hội tụ hoặc benchmark chất lượng trên dữ liệu thật.
