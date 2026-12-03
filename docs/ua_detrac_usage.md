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

## Transform và augment

Các transform dùng chung nằm trong **một file** `src/data/transform.py`:

- `ToTensor`: ảnh RGB thành tensor float32 `[3, H, W]`, giá trị `[0, 1]`.
- `Compose`: chạy các transform theo thứ tự.
- `RandomHorizontalFlip`: lật ngang ảnh, box và vùng ignore cùng nhau.
- `ColorJitter`: đổi ngẫu nhiên độ sáng, tương phản, độ bão hòa bằng Torchvision.
- `GaussianBlur`: làm mờ ảnh bằng Torchvision, giữ nguyên vị trí box.
- `RandomGrayscale`: chuyển ảnh sang xám, giữ 3 kênh và nhãn gốc.
- `Normalize`: áp dụng `(image - mean) / std` theo từng kênh; mặc định dùng ImageNet.

Mỗi transform nhận một ảnh, hoặc cặp `(image, target)` nếu cần cập nhật nhãn.
Ví dụ gắn augment vào Dataset:

```python
from src.data.transform import ColorJitter, Compose, GaussianBlur, RandomGrayscale, RandomHorizontalFlip
from src.data.ua_detrac import UADetracDataset

dataset = UADetracDataset(
    "/path/to/dataset-root",
    video_ids=["MVI_20011"],
    mask_ignored=True,
    transforms=Compose([
        RandomHorizontalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        GaussianBlur(kernel_size=3, sigma=(0.1, 2.0), p=0.2),
        RandomGrayscale(p=0.1),
    ]),
)
image, target = dataset[0]
```

Để bật augment qua DataLoader, thêm các giá trị sau vào phần `data` của YAML:

```yaml
augment_enabled: true
horizontal_flip_prob: 0.5
color_jitter_prob: 0.8
brightness: 0.2
contrast: 0.2
saturation: 0.2
blur_prob: 0.2
blur_kernel_size: 3
blur_sigma: [0.1, 2.0]
grayscale_prob: 0.1
```

Các giá trị trên là ví dụ để chạy thử. `augment_enabled: false` tắt toàn bộ
augment, kể cả khi các xác suất khác đang lớn hơn `0`. Đặt xác suất của một
phương pháp bằng `0` để tắt riêng phương pháp đó; `1` để luôn áp dụng.
Brightness/contrast/saturation là mức thay đổi màu, không phải xác suất.

Mặc định `augment_enabled: true`, `color_jitter_prob: 1.0`; mức đổi màu và
các xác suất flip/blur/grayscale đều bằng `0`, nên mặc định ảnh không được augment.
Chỉ train dùng augment ngẫu nhiên; val/test không dùng.
Tắt augment vẫn giữ chuyển tensor, normalize ở model và xử lý ignore theo config.
Dataset tự gọi `ToTensor` trước augment và tô xám vùng ignore sau augment màu,
nên vùng ignore vẫn giữ giá trị `0.5`.

Box và vùng ignore dùng cho train được lật theo ảnh; các trường tọa độ XML gốc
và metadata như orientation/speed được giữ nguyên để đối chiếu dữ liệu nguồn.
Các augment hiện tại không đổi kích thước ảnh hoặc loại thêm box.
Làm mờ, chuyển xám và đổi màu không thay đổi hình học, nên giữ nguyên box,
tên lớp, ID xe và metadata; lật ngang cập nhật box và vùng ignore cùng ảnh.

Dataset và inference dùng chung `ToTensor`, trả ảnh `[0, 1]`.
**Normalize chỉ được gọi khi chuẩn bị đầu vào model**: DETR và các adapter
Torchvision dùng lớp `Normalize` trong file chung, không có phép normalize
riêng trong code model. Không thêm `Normalize` vào chuỗi augment của Dataset
khi dùng các adapter này, vì model sẽ normalize đầu vào.
YOLO và Dummy tiếp tục nhận ảnh `[0, 1]` theo cách xử lý hiện tại.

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
