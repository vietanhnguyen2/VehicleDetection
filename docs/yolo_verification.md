# Kiểm chứng YOLO26m trên CPU — 14/12/2026

**Kết luận.** Bản `bbd1b2a` trên nhánh `feat/yolo26m-from-scratch` nạp được
backbone COCO, cập nhật cả backbone, neck và hai nhánh head bằng MuSGD, lưu
checkpoint và tiếp tục train. Có hai điểm cần lưu ý khi gán nhãn và giới hạn
đầu ra. Các phép thử dùng ảnh tổng hợp, chưa đo độ chính xác trên dữ liệu thật,
tốc độ hội tụ, FPS hay mức dùng VRAM trên GPU.

| Phép kiểm tra | Kết quả |
| --- | --- |
| [7 test YOLO26m](../tests/test_yolo26m.py) | 7 qua, gồm phép đối chiếu với checkpoint COCO |
| Data loader, checkpoint, optimizer, trainer, evaluator và CLI dùng chung | 79 qua, 1 bỏ qua vì thiếu SOICT thật, 2 bị loại bởi bộ lọc `-k 'not fcos'` |
| `ruff check src tests` | Qua |
| Hai bước MuSGD với toàn bộ model | Hoàn tất bước 1, nạp lại checkpoint và hoàn tất bước 2 |
| Lệnh test với dữ liệu mẫu theo định dạng UA-DETRAC và SOICT | Đã ghi JSON và báo cáo văn bản cho cả hai |
| CUDA, AMP và kết quả test chính thức | Chưa xác minh |

## 1. Phạm vi và môi trường

- macOS 15.8.3 arm64, CPU, FP32, Python 3.13.18, PyTorch 2.15.0,
  torchvision 0.29.2, Ultralytics 8.4.231, pycocotools 2.0.11.
- [Preset trong Git](../configs/experiments/yolo26m.yaml) dùng bốn lớp
  `car, bus, van, others`. [Hướng dẫn YOLO26m](yolo_usage.md) mô tả cách
  chuẩn bị môi trường và tải trọng số.
- Đối chiếu số học với Ultralytics chỉ bao gồm đầu ra backbone trên cùng
  đầu vào và trọng số. Các phần còn lại được kiểm tra theo hành vi của
  code trong repo. Chưa xác minh toàn bộ quá trình train khớp với Ultralytics.

## 2. Kiến trúc và trọng số

[Adapter](../src/detectors/local/yolo26m.py) nhận ảnh RGB trong khoảng [0, 1],
thêm số 0 bên phải và dưới để kích thước chung của batch chia hết cho 32.
Model giữ độ phân giải gốc. Toàn bộ **21.779.056 tham số** đều có thể học.

| Khối | Số tham số | Hành vi đã kiểm tra |
| --- | ---: | --- |
| [Backbone](../src/models/yolo26m/backbone.py) | 10.352.192 | Nạp 300 tensor, gồm tham số và trạng thái BatchNorm. Tạo P3, P4, P5 ở stride 8, 16, 32 |
| [Neck](../src/models/yolo26m/neck.py) | 8.622.080 | Ghép đặc trưng hai chiều, trả 256, 512, 512 kênh |
| [Head](../src/models/yolo26m/head.py) | 2.804.784 | Hai nhánh độc lập, mỗi nhánh có 1.402.392 tham số và dự đoán 4 khoảng cách LTRB cùng 4 logit lớp |

[Bộ nạp](../src/models/yolo26m/pretrained_backbone.py) kiểm tra SHA-256 của
[`yolo26m.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt)
rồi nạp lớp 0–10 bằng `strict=True`. File thiếu hoặc sai mã băm đều làm dừng
khởi tạo. Với cùng seed 42, mọi tensor ban đầu của neck và head khớp tuyệt đối
với model khởi tạo từ đầu. BatchNorm dùng `eps=0.001` và `momentum=0.03`.

Các kích thước dưới đây dùng thứ tự **cao × rộng**. Cả hai nhánh đều cho
`boxes` và `scores` hữu hạn, cùng dạng `[1, 4, số điểm]`.

| Ảnh tổng hợp | Sau padding | P3 | P4 | P5 | Số điểm |
| --- | --- | --- | --- | --- | ---: |
| 540 × 960 | 544 × 960 | 68 × 120 | 34 × 60 | 17 × 30 | 10.710 |
| 720 × 1280 | 736 × 1280 | 92 × 160 | 46 × 80 | 23 × 40 | 19.320 |

Trên ảnh 540 × 960 với seed 42, sai số tuyệt đối lớn nhất so với đầu ra
lớp 4, 6, 10 của checkpoint lần lượt là **0, 0 và 3,34 × 10⁻⁶**.
Cả ba qua `torch.testing.assert_close` với `rtol=1e-5`, `atol=5e-6`.
[Attention cục bộ](../src/models/yolo26m/blocks.py) nhân hệ số sau phép
nhân ma trận. Bản 8.4.231 nhân hệ số vào query trước, nên có thể làm tròn khác trong FP32.

## 3. Train và suy luận

- [Gán nhãn](../src/training/yolo26m/target_assignment.py) mở rộng mỗi cạnh nhỏ
  hơn 16 pixel lên 16 khi tìm ứng viên, giữ box gốc cho loss. Nhánh one-to-many
  (O2M) lấy top 10. Nhánh one-to-one (O2O) lấy top 7 rồi giữ tối đa một điểm
  cho mỗi nhãn sau khi xử lý xung đột.
- [Loss](../src/training/yolo26m/loss.py) của mỗi nhánh bằng
  `7.5 × loss_box + 0.5 × BCE + 1.5 × loss_distance`. Hai phần hồi quy dùng
  `1 − CIoU` và L1 chuẩn hóa, có trọng số theo chất lượng mục tiêu.
  Với hai ảnh không có nhãn, loss tổng hữu hạn, loss box và khoảng cách đều
  bằng 0. Khi chỉ lan truyền ngược từ O2O, chỉ tham số O2O nhận gradient.
- [ProgLoss](../src/detectors/local/yolo26m.py) chuyển trọng số O2M/O2O từ
  0,8/0,2 sang 0,1/0,9 theo số bước cập nhật thành công. [Trainer](../src/training/trainer.py)
  cắt chuẩn gradient ở 10 theo preset. Nhánh xử lý tràn số AMP mới được đọc
  trong code, chưa chạy trên GPU.
- [MuSGD](../src/training/musgd.py) dùng `muon=0.2`, `sgd=1.0`, momentum 0,9
  và Nesterov. [Scheduler](../src/training/optimization.py) khởi động với 1%
  LR cơ sở, giữ LR rồi giảm theo cosine. Bảng sau đếm tensor tham số, mỗi
  tensor chỉ nằm trong một nhóm.

| Nhóm tham số | Số tensor | LR cơ sở | LR bước đầu | Weight decay |
| --- | ---: | ---: | ---: | ---: |
| Kernel convolution ngoài tháp phân lớp | 106 | 0.005 | 0.00005 | 0.0001 |
| Bias và BatchNorm ngoài tháp phân lớp | 206 | 0.005 | 0.00005 | 0 |
| Kernel convolution trong hai tháp phân lớp | 30 | 0.015 | 0.00015 | 0.0001 |
| Bias và BatchNorm trong hai tháp phân lớp | 54 | 0.015 | 0.00015 | 0 |

MuSGD kết hợp Muon và SGD cho các kernel convolution. Bias và BatchNorm dùng phần SGD.
Khi suy luận, adapter chỉ chạy O2O, [giải mã LTRB sang XYXY](../src/models/yolo26m/geometry.py),
áp dụng sigmoid, chọn top-k, cắt box theo kích thước gốc và loại box lỗi.
Không có bước NMS. Ngưỡng mặc định là **0,001 khi đánh giá** và **0,25 khi dự đoán**.
Với ngưỡng 0 trên hai ảnh 95 × 127 và 84 × 103, mỗi ảnh trả 100 box hữu hạn,
có diện tích dương, nằm trong biên ảnh và có nhãn từ 0 đến 3.

## 4. Kết quả train, resume và đánh giá

Lần chạy `yolo26m_verify_20261214.FRlqMm` dùng seed 42, bốn ảnh train và hai
ảnh validation tổng hợp 96 × 128, batch 2. Trainer có mục tiêu hai bước từ đầu
để giữ đúng lịch ProgLoss và LR. Sau bước đầu, tiến trình mới dùng
`last_checkpoint.pth` và đường dẫn COCO không tồn tại để kiểm tra resume.

| Bước | O2M / O2O | LR thường / phân lớp | Loss tổng |
| --- | --- | --- | ---: |
| 1, khởi tạo backbone COCO | 0,8 / 0,2 | 0.00005 / 0.00015 | 8,240939 |
| 2, sau resume | 0,1 / 0,9 | 0.002525 / 0.007575 | 7,055646 |

- Sau bước 1, so với khởi tạo cùng seed, số tensor tham số thay đổi là
  149/150 ở backbone, 94/114 ở neck, 49/66 ở O2M và 38/66 ở O2O.
  Sau resume, cả bốn kernel được lấy mẫu, mỗi phần một kernel, đều thay đổi thêm.
- Sau bước 2, `global_step=2`, `validation_pending=false`. Các tensor trong
  model và trạng thái MuSGD đều hữu hạn. `final_weights.pth` khớp chính xác
  với trạng thái model trong `last_checkpoint.pth`.
- [CLI evaluate](../src/cli/evaluate.py) dùng backend COCO, ngưỡng 0,001
  và giới hạn 100. [CLI infer](../src/cli/infer.py) ghi ảnh 127 × 91 với
  0 detection trên ảnh xám đồng nhất. Hai batch có dữ liệu và trọng số
  loss khác nhau, nên hai giá trị loss chưa cho biết tốc độ hội tụ.
- Chạy riêng `--split test` với [mẫu UA-DETRAC](../tests/test_ua_detrac.py)
  gồm hai ảnh JPEG và XML, cùng [mẫu SOICT](../tests/test_soict.py) gồm
  một ảnh và COCO JSON. UA-DETRAC dùng checkpoint của lần train thử một bước.
  SOICT dùng trọng số khởi tạo để kiểm tra đường đi dữ liệu. Cả hai lần đều
  ghi `eval_test.json` và `eval_test.report.txt`. Các số mAP trên mẫu này
  không dùng để đánh giá chất lượng phát hiện.

### Các cấu hình đã đọc

Hai YAML Kaggle nằm trong `outputs/yolo26m_kaggle_dual/yolo26m-kaggle/configs/experiments/`
ở máy kiểm tra. Thư mục này nằm ngoài Git. 74 file Python trong `src/` của
gói khớp với repo. **Hai file YAML có SHA-256 khác bản ghi trong
`SHA256SUMS`**. Bảng ghi giá trị đọc trực tiếp ngày 14/12, chưa xác nhận
các lần train trước trên Kaggle dùng đúng các giá trị này.

| Cấu hình | Bước tối đa | Warmup | Validation / lưu định kỳ | Patience | Stride train / val / test |
| --- | ---: | ---: | ---: | ---: | --- |
| Git, `yolo26m.yaml` | 15.000 | 500 | 1.500 / 1.500 | 5 | 10 / 10 / 1 |
| Kaggle, `yolo26m_ua_detrac.yaml` | 50.000 | 1.000 | 2.000 / 2.000 | 10 | 5 / 10 / 10 |
| Kaggle, `yolo26m_soict.yaml` | 24.000 | 500 | 2.000 / 1.500 | 10 | 1 / 1 / 1 |

Khi báo cáo kết quả, dùng `resolved_config.json` của đúng lần train và
`config` trong `eval_test.json` của lần test. Stride 10 chỉ lấy một phần
số frame của stride 1. Với SOICT, thứ tự lớp là `car, motorbike, tourist bus, truck`.
Cả hai dataset đều có bốn lớp nên nạp được file trọng số chưa đủ để xác nhận
đúng ý nghĩa từng lớp.

## 5. Hai trường hợp cần lưu ý

### Gán nhãn khi các ứng viên cùng có chất lượng bằng 0

Trong [`select_positives`](../src/training/yolo26m/target_assignment.py),
các box ngoài vùng hợp lệ nhận giá trị 0 trước `argmax`. Nếu nhiều box cùng
chọn một điểm và mọi CIoU sau khi chặn âm đều bằng 0, `argmax` có thể trả
về box đầu tiên dù box đó nằm ngoài vùng hợp lệ.

Đã tái hiện với điểm `(12, 12)`, ba box nhãn `[40,40,60,60]`, `[5,5,20,20]`,
`[6,6,21,21]` và box dự đoán `[100,100,130,130]`. Mặt nạ ứng viên là
`[False, True, True]`, còn kết quả chọn là `[True, False, False]`. Điểm này
có chất lượng mục tiêu bằng 0 nên đóng góp trực tiếp vào hai phần loss hồi quy
bằng 0 trong ví dụ trên. Chưa đo tần suất hay tác động lên mAP trong dữ liệu thật.

### Giới hạn của adapter và evaluator là hai thiết lập riêng

[`ModelConfig`](../src/config/model.py) khai báo `detections_per_img`.
[`predict()`](../src/detectors/local/yolo26m.py) đọc `max_detections` từ model,
với giá trị dự phòng 100. Đổi riêng `model.detections_per_img` thành 1
vẫn trả 100 box trên ảnh thử với ngưỡng 0. [Evaluator](../src/evaluation/metrics.py)
đọc `evaluation.max_detections` riêng. Preset đang dùng 100 ở cả hai nơi
nên phép thử này không làm thay đổi kết quả cấu hình mặc định.

Có thể tái hiện hai trường hợp trên bằng đoạn sau trong môi trường của repo.

```python
import torch
from src.config import load_experiment_config
from src.detectors import build_detector
from src.training.yolo26m.target_assignment import candidate_mask, select_positives

points = torch.tensor([[12., 12.]])
boxes = torch.tensor([[40., 40., 60., 60.], [5., 5., 20., 20.], [6., 6., 21., 21.]])
mask = candidate_mask(points, boxes)
zeros = torch.zeros(3, 1)
chosen = select_positives(zeros, zeros, mask, top_k=10)
print(mask.flatten().tolist(), chosen.flatten().tolist())

torch.manual_seed(42)
cfg = load_experiment_config("configs/experiments/yolo26m.yaml",
                             overrides=["model.detections_per_img=1"])
detector = build_detector(cfg.model)
torch.manual_seed(42)
images = [torch.rand(3, 95, 127), torch.rand(3, 84, 103)]
print(len(detector.predict(images, score_thresh=0.0)[0].boxes))
```

## 6. Cách chạy lại

Từ thư mục gốc, chuẩn bị môi trường và `weights/yolo26m.pt` theo
[phần khởi động](yolo_usage.md#quick-start-run-the-model-on-a-macbook-cpu).
Với Python 3.13 trên macOS, `uv.lock` ghi Ultralytics 8.4.226. Đợt kiểm tra
này dùng 8.4.231. Kiểm tra phiên bản thực tế và số test bị bỏ qua, nhất là khi
thiếu checkpoint hoặc MuSGD.

```bash
source .venv/bin/activate
export YOLO_OFFLINE=true OMP_NUM_THREADS=2
python -c 'from importlib.metadata import version; print(version("ultralytics"))'
shasum -a 256 weights/yolo26m.pt
ruff check src tests
python -m pytest -q -ra tests/test_yolo26m.py
python -m pytest -q -ra tests/test_ua_detrac.py tests/test_soict.py \
  tests/test_checkpointing.py tests/test_optimization.py tests/test_trainer_e2e.py \
  tests/test_evaluation.py tests/test_cli.py -k 'not fcos'
```

SHA-256 của checkpoint đã kiểm tra là
`401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`.

Chạy hai bước trên dữ liệu tổng hợp trong thư mục mới. Đặt `PYTHONHASHSEED`
trước khi khởi động Python vì [dataset mẫu](../src/data/dummy.py) dùng
`hash(self.split)` để sinh nhãn. Tham số `model.weights=absent.pt` chỉ dùng
để thử khôi phục checkpoint. Dataset `dummy` có tập validation và không có tập test.

```bash
mkdir -p outputs
export RUN="$(mktemp -d outputs/yolo26m_verify.XXXXXX)"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
python - <<'PY'
import os
from src.config import load_experiment_config
from src.training import build_training
cfg = load_experiment_config("configs/experiments/yolo26m.yaml", overrides=[
    "device=cpu", "data.dataset=dummy", "data.image_size=[96,128]",
    "data.num_train_samples=4", "data.num_val_samples=2",
    "loader.train_batch_size=2", "loader.eval_batch_size=2",
    "loader.num_workers=0", "loader.pin_memory=false", "training.amp_enabled=false",
    "training.max_iterations=2", "training.logging.log_interval=1",
    "output_dir=" + os.environ["RUN"],
])
trainer = build_training(cfg)
trainer.train(max_iterations=1)
assert trainer.global_step == 1
PY
python -m src.cli.train --config "$RUN/resolved_config.json" \
  --resume "$RUN/checkpoints/last_checkpoint.pth" --override model.weights=absent.pt
python -m src.cli.evaluate --config "$RUN/resolved_config.json" \
  --weights "$RUN/checkpoints/final_weights.pth" --split val --output "$RUN/eval_val.json"
python -c 'import sys; from PIL import Image; Image.new("RGB",(127,91),"gray").save(sys.argv[1])' "$RUN/input.png"
python -m src.cli.infer --config "$RUN/resolved_config.json" \
  --weights "$RUN/checkpoints/final_weights.pth" --input "$RUN/input.png" --output "$RUN/pred.png"
```

Đối chiếu `training_history.jsonl` với hai bước ở mục 4, kiểm tra
`run_summary.json`, `eval_val.json`, `eval_val.report.txt` và `pred.png`.
Khi chạy chính thức, chọn `best_weights.pth` theo validation mAP và cố định
danh sách lớp, stride, ngưỡng, backend và tập test trước khi đo.
