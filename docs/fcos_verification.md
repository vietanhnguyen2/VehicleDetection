# Kiểm chứng FCOS với implementation gốc — 2026-12-04

## Kết luận và phạm vi

Luồng FCOS hiện tại hoạt động trong các kiểm tra CPU đã chạy. Khi dùng cùng
weights, dữ liệu và recipe, phép tính cốt lõi khớp chính xác với implementation
gốc (`rtol=0`, `atol=0`). Không thể gọi hai workflow mặc định là giống hoàn toàn:
dataset, augmentation, một số hyperparameter và checkpoint format khác nhau.

Nguồn gốc được người dùng xác nhận:
`D:\Downloads\CV from Scratch\Object Detection\Pytorch_implementation\FCOS`.
Đã đọc model, transforms/dataset, assignment, loss, trainer, postprocess,
evaluation, inference, checkpoint và các thiết lập của notebook VOC0712.
Không thay đổi implementation gốc hoặc tải dữ liệu/weights.

Môi trường kiểm tra: Windows, Python 3.14.0, PyTorch 2.15.0+cpu, một CPU thread
cho phép đối chiếu tensor. Không có CUDA.

## Đường đi hiện tại

Train:

```text
YAML → build_training → UA-DETRAC Dataset/DataLoader
    → ToTensor → augmentation train nếu cấu hình có tác dụng → masking D7
    → Trainer.train_one_step → FCOSDetector.compute_loss
    → Normalize → padding đáy/phải (bội số 32)
    → ResNet50 → FPN P3–P7 → head (class / ltrb / centerness)
    → TargetAssigner → focal + centerness-weighted GIoU + BCE centerness
    → backward → gradient clipping nếu bật → optimizer → scheduler
    → validation, checkpoint, history và biểu đồ theo cấu hình
```

Inference:

```text
PIL/frame → Predictor.ToTensor → FCOSDetector.predict
    → Normalize → padding → network forward
    → sigmoid class/centerness → sqrt(class × centerness)
    → bỏ padding/đầu ra không hợp lệ → score threshold → top-k mỗi level
    → decode XYXY → clip / lọc box nhỏ → gộp P3–P7 → NMS theo lớp
    → giới hạn số detection → trả box/score/label → Predictor vẽ ảnh
```

FCOS hiện không resize ở cả train lẫn predict. Ảnh gốc 960×540 được padding
thành tensor có H×W = 544×960. Phần nhân tọa độ trong postprocess có hệ số 1
khi kích thước ảnh trước/sau tiền xử lý bằng nhau.

## Các phần đã so sánh bằng số

Script: [`scripts/verify_fcos_reference.py`](../scripts/verify_fcos_reference.py).
Script nạp code gốc trực tiếp, chuyển đổi contract box/label, đồng bộ weights và
cấu hình cần so sánh, rồi assert từng tensor và state.

| Kiểm tra | Kết quả |
| --- | --- |
| Toàn bộ key, shape và giá trị state_dict kiến trúc cùng 4 lớp | Khớp chính xác; load strict=True |
| ToTensor, Normalize, padding với ảnh kích thước lẻ/khác nhau | Khớp chính xác |
| Features P3–P7 và cả ba nhánh dự đoán thô | Khớp chính xác |
| Target assignment, 12 trường hợp với radius 0 và 1.5 | Khớp chính xác sau đổi XYWH→XYXY và nhãn |
| Focal, GIoU và centerness loss | Khớp chính xác với cùng cấu hình |
| Postprocess ở score threshold 0, 0.05 và 1 | Box/score khớp chính xác; nhãn mới = nhãn cũ − 1 |
| NMS với các ứng viên tổng hợp chồng lấp qua nhiều level/lớp | Khớp chính xác |
| Hai bước train qua Trainer thật của cả hai bản | Loss, toàn bộ weights/BN buffers và momentum khớp chính xác |
| Forward và tính loss với ảnh gốc UA-DETRAC 960×540 | Kích thước padding đúng, dự đoán/loss hữu hạn |

Các trường hợp assignment gồm GT rỗng, box chồng lấp, đủ bốn lớp, giới hạn
regression range, padding và box ngẫu nhiên với seed cố định. So sánh train dùng
SGD LR 0.001, không scheduler, không gradient clipping hoặc augmentation, nhằm
cô lập phép tính tích hợp; không chứng minh hai recipe mặc định tương đương.

## Những khác biệt với bản gốc

| Phần | Bản gốc | Hiện tại |
| --- | --- | --- |
| Dataset/lớp | VOC0712, 20 lớp | UA-DETRAC, 4 lớp, split theo cảnh |
| Contract target | XYWH, nhãn 1..C | XYXY, nhãn 0..C−1; loss nội bộ vẫn dùng 1..C |
| Vị trí Normalize | Dataset; inference dùng cùng transform | Detector; áp dụng một lần trước padding |
| Augment train mặc định | Flip 0.5, jitter 0.2 và random resize cạnh ngắn 640..800, cạnh dài tối đa 1333 | Có công tắc augment nhưng YAML FCOS chưa đặt xác suất/mức có tác dụng; không random resize |
| Resize khi val/inference | Không resize với augmentation=False | Không resize |
| Center sampling | Radius 0 | YAML radius 1.5 |
| Batch train / LR / ngân sách | 2 / 0.001 / 10,000 update | 4 / 0.005 trước warmup / 15,000 update |
| Scheduler / clipping | Không scheduler mặc định; StepLR tùy chọn; không clipping trong trainer | WarmupCosineLR và clip norm 10 |
| Backbone pretrained | Constructor mặc định false; notebook đặt PRETRAINED_BACKBONE=True | YAML mặc định false; ImageNet là tùy chọn |
| Ignore train | VOC difficult boxes làm điểm background bên trong thành ignore | UA-DETRAC D7: Dataset tô xám vùng ignore, loại GT bị phủ ≥50% |
| Ignore/evaluation | VOC difficult / COCO-style metrics | UA-DETRAC D6, COCOeval và subgroup size/occlusion |
| Resume | State model/optimizer/scheduler/scaler/sampler, không lưu RNG | Bổ sung RNG Python/NumPy/Torch và generator DataLoader |

Các thay đổi về dataset và quy tắc D6/D7 theo quyết định đã có của project.
Khác recipe có thể thay đổi kết quả train; không tự thay YAML để khớp bản gốc
trong lượt audit này. ColorJitter hiện dùng tensor/Torchvision, bản gốc dùng PIL
ImageEnhance, nên cũng không coi augmentation hai bản là giống từng bit.

Checkpoint gốc không dùng trực tiếp để resume wrapper mới: bản gốc ghi format 4,
bản hiện tại dùng format 1, các key model hiện có prefix `network.` và classifier
20/4 lớp có shape khác. So sánh strict=True phía trên là giữa hai **network**
cùng số lớp, không phải kiểm chứng nạp checkpoint VOC vào detector UA-DETRAC.

## Kiểm tra chạy thực tế

- 97 test FCOS/UA-DETRAC pass trong 47.80 giây.
- Toàn bộ 193 test pass trong 71.65 giây, gồm trainer, checkpoint/resume,
  evaluator, transforms, CLI và inference ảnh/folder.
- Ruff trên `src`, `tests` và script đối chiếu pass; `git diff --check` pass
  (Git chỉ cảnh báo line ending có sẵn của uv.lock).
- CLI train dùng YAML FCOS và dữ liệu giả 64×96: hai update, validation mỗi update
  bằng COCOeval, lưu best/final weights và resume checkpoint, history và biểu đồ.
- CLI evaluate nạp final weights, chạy validation và xuất JSON/text report.
- CLI infer nạp weights, chạy hai frame khác kích thước theo batch và lưu ảnh
  đúng kích thước đầu vào. Kết quả được kiểm tra bằng assert.

Các kết quả mAP trên dữ liệu giả chỉ kiểm tra đường chạy, không dùng làm kết quả
chất lượng mô hình. Tests JPEG/XML UA-DETRAC dùng dữ liệu mẫu được tạo local.

Lệnh chính để chạy lại:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.test_tmp/fcos_verify_full_20261204
.\.venv\Scripts\python.exe -m ruff check src tests scripts/verify_fcos_reference.py
.\.venv\Scripts\python.exe -m scripts.verify_fcos_reference --reference-root 'D:\Downloads\CV from Scratch\Object Detection\Pytorch_implementation\FCOS' --output outputs/fcos_verification/reference_comparison.json
```

Pytest lần đầu trong sandbox bị lỗi quyền thư mục tạm Windows. Hai lượt pass trên
được chạy ngoài sandbox với thư mục tạm riêng trong repo; không sửa code để né lỗi.
Khi chạy lại, dùng đường dẫn basetemp mới nếu thư mục cũ có lỗi quyền.

Artifact local nằm trong `outputs/fcos_verification/` (ngoài Git):
`reference_comparison.json`, `workflow_checks.json`, `evaluate.json`,
`evaluate.report.txt`, `benchmark_probe.json`, `frames/`, `predictions/`,
và `cli_smoke/` (config thực tế, logs, checkpoints, history, biểu đồ).

## Vấn đề phát hiện ngoài core FCOS

**Benchmark không thực thi cờ `include_postprocess=False`.**
`benchmark_detector()` luôn gọi `model.predict()` cho warmup và measurement,
nên vẫn chạy decode/NMS. Đã đặt cờ false, gắn bộ đếm vào
`FCOSPostProcessor.__call__` và đo một iteration: bộ đếm bằng 1. JSON benchmark
vẫn ghi cờ false, vì vậy metadata không phản ánh đúng phạm vi phép đo.

Với YAML FCOS hiện tại đặt true, benchmark đo cả tiền xử lý tensor, network và
postprocess như đường predict. Chưa sửa lỗi chung này trong lượt kiểm chứng.
Không coi con số đo trên dữ liệu giả CPU là benchmark nghiên cứu.

## Chưa kiểm chứng

- CUDA FP16/AMP/overflow trên GPU thật; máy local chỉ có PyTorch CPU.
- Toàn bộ UA-DETRAC thật, multi-worker trên Linux/Kaggle, train hội tụ hoặc mAP thực.
- Resume augmentation giống từng bit với nhiều worker/prefetch; worker RNG chưa
  được lưu. Test resume RNG hiện có xác nhận trường hợp num_workers=0.
- Hiệu quả của recipe mới so với recipe VOC gốc; cần experiment có kiểm soát.

Chỉ thêm script đối chiếu và tài liệu audit; không đổi model, loss, training recipe
hay benchmark implementation trong lượt này.
