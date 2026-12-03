# Sử dụng dữ liệu UA-DETRAC

Chạy các lệnh từ thư mục gốc repository, trong môi trường đã cài PyTorch,
NumPy và Pillow (`uv sync --group train --group dev` nếu dùng uv).

## Đường dẫn dataset

`data.root` và `--root` nhận **folder tổng**, với cấu trúc Kaggle cố định:

```text
<dataset-root>/
├── DETRAC-Images/DETRAC-Images/MVI_xxxxx/img00001.jpg
├── DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML/MVI_xxxxx.xml
└── DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML/MVI_xxxxx.xml
```

Mỗi video có một XML chứa nhãn cho nhiều frame. Chỉ các frame có trong XML
và phù hợp với stride mới được lấy; ảnh JPEG không có frame tương ứng trong
XML được bỏ qua. Frame có XML nhưng thiếu JPEG sẽ báo lỗi khi đọc ảnh.

## Cấu hình DataLoader

Đặt các phần sau vào YAML thí nghiệm của bạn, cùng với cấu hình model/train:

```yaml
data:
  dataset: ua_detrac
  root: /path/to/dataset-root
  split_config: configs/ua_detrac_split.json
  train_stride: 10
  val_stride: 10
  test_stride: 1
  mask_ignored_on_train: true

loader:
  train_batch_size: 4
  eval_batch_size: 4
  num_workers: 0
  pin_memory: false
  shuffle_train: true
  drop_last_train: false
  resumable: true
```

- Train/val được chia theo trọn nhóm cảnh trong split JSON; test dùng XML test chính thức.
- `model.class_names` phải có đúng thứ tự `[car, bus, van, others]` như split JSON.
- Stride lấy từ YAML: `10` chọn frame `1, 11, 21, ...`; test mặc định lấy đầy đủ.
- Train tô vùng ignore bằng xám `0.5` và bỏ box có ít nhất 50% diện tích trong hợp vùng ignore.
  Val/test giữ nguyên ảnh và box để evaluator xử lý ignore.
- `num_workers: 0` tiện để kiểm tra lỗi trước; có thể tăng khi chạy trên server.

Đọc thử một batch mà không tạo model:

```python
from src.config import load_experiment_config
from src.data import build_dataloaders

config = load_experiment_config(
    "configs/experiments/fcos_r50_fpn.yaml",
    overrides=["data.root=/path/to/dataset-root", "loader.num_workers=0"],
)
loaders = build_dataloaders(config)
images, targets = next(iter(loaders.train))
print(len(images), images[0].shape)
print(targets[0]["video_id"], targets[0]["frame_num"])
print(targets[0]["boxes"].shape, targets[0]["labels"].tolist())
```

Đoạn trên chỉ dùng phần config/data, không khởi tạo adapter FCOS hoặc tải weights.
Batch là hai list ảnh/target; padding được xử lý trong phần chuẩn bị đầu vào của model.

## Vẽ box để kiểm tra

```bash
python -m scripts.preview_ua_detrac --root "/path/to/dataset-root" --video MVI_20011 --count 6 --output outputs/ua_preview/raw
python -m scripts.preview_ua_detrac --root "/path/to/dataset-root" --video MVI_20011 --count 6 --mask-ignored --output outputs/ua_preview/train
```

Ảnh PNG giữ kích thước gốc, tên file chứa video và số frame.
Box có màu theo lớp: car xanh lá, bus xanh lam nhạt, van tím, others cam.
Nhãn dạng `car #7` gồm tên lớp và ID xe; viền vàng là vùng ignore.
Lệnh thứ hai hiển thị ảnh đã tô xám và các box còn lại sau xử lý train.
So sánh hai folder để kiểm tra box bị loại và vùng được che.

`--stride` mặc định là `10`; `--count` giới hạn số ảnh và chọn mẫu rải đều
trong các frame đã lấy. Dùng `--video` để chỉ đọc nhãn một video khi xem thử.
`--split test` đọc XML test chính thức; không dùng cùng `--mask-ignored`.
Script preview không chia train/val theo nhóm cảnh; việc chia này thuộc builder DataLoader.

## Gọi từ notebook Kaggle

Đặt thư mục làm việc của notebook về thư mục gốc repo trước khi import.
Thay `dataset_root` bằng folder tổng trong Kaggle, giữ đúng cấu trúc lồng bên trên:

```python
from pathlib import Path
from IPython.display import display
from PIL import Image
from scripts.preview_ua_detrac import main

dataset_root = "/path/to/dataset-root"
output = "/kaggle/working/ua_preview"
main([
    "--root", dataset_root,
    "--video", "MVI_20011",
    "--count", "6",
    "--mask-ignored",
    "--output", output,
])

for path in sorted(Path(output).glob("*.png")):
    with Image.open(path) as image:
        display(image.copy())
```

Khi kiểm tra dữ liệu thật, xem cả batch train/val/test và overlay thường/masking.
Kiểm tra box khớp xe, đúng tên lớp, đúng số frame và vùng ignore được xử lý đúng.
Bộ test local dùng JPEG/XML mẫu; việc chạy dataset thật trên Kaggle/server do người dùng thực hiện.
