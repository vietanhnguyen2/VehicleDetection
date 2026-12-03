# Handoff — tiến độ và bước tiếp theo

File này dành cho người/agent tiếp nhận công việc. Context chung, mục tiêu và
nguyên tắc nghiên cứu nằm trong [`AGENTS.md`](../AGENTS.md); file này chỉ ghi
**đã làm gì, đang ở đâu, làm gì tiếp**. Cập nhật mỗi khi xong một bước hoặc
chốt một quyết định (ghi ngày, mới nhất ở trên cùng trong phần Nhật ký).

## Trạng thái nhanh

- **Giai đoạn hiện tại:** Khung đa mô hình và data/transform đã merge vào `dev` qua PR #1/#2. Trên nhánh `feat/fcos-from-scratch`, người dùng đã duyệt kiến trúc FCOS và việc bỏ adapter Torchvision, yêu cầu commit phần này.
- **Registry dữ liệu:** `build_dataloaders(config)` đã hỗ trợ `dummy` và `ua_detrac`; UA-DETRAC trả đủ bộ nạp train/val/test từ ảnh/XML.
- **Transform dùng chung:** `src/data/transform.py` chứa chuyển tensor, compose, augment và normalize. Augment train có công tắc chung và xác suất từng phép; Dataset vẫn trả `[0, 1]` và model gọi Normalize dùng chung. Đã merge qua PR #2.
- **Triển khai mô hình:** tự viết cả bốn kiến trúc từ đầu; adapter thư viện hiện tại chỉ là khung tích hợp ban đầu, cần thay bằng model tự triển khai.
- **FCOS:** đã có kiến trúc tự viết và đã bỏ adapter Torchvision theo review. Chưa đăng ký FCOS trong registry đến khi nối loss/predict; YAML FCOS chưa dùng để train được ở checkpoint này.
- **Việc tiếp theo:**
  1. Phần tiếp theo là target assignment/loss, rồi decode/NMS và tích hợp config/registry; chờ người dùng yêu cầu tiếp tục.
  2. Người dùng chạy thử loader và overlay trên dataset thật ở Kaggle/server; agent không cần tải dataset hoặc chạy dữ liệu thật tại local.
- **Đã được người dùng duyệt:** kiến trúc FCOS tái sử dụng từ code standalone, bỏ adapter Torchvision và commit phần này (2026-12-03). Chưa yêu cầu push phần FCOS.
- **Còn mở:** độ phân giải đầu vào / deadline / mức tích hợp đếm xe.

## Quyết định đã chốt

| Ngày | Quyết định | Lý do |
| --- | --- | --- |
| 2026-12-03 | **Tự triển khai từ đầu cả bốn model**, không dùng detector dựng sẵn từ Torchvision / Hugging Face / Ultralytics làm triển khai cuối | Người dùng xác nhận khi duyệt khung code và yêu cầu mở PR vào `dev`; giữ giao diện dùng chung để tích hợp model tự viết |
| 2026-11-22 | Dataset chính là **UA-DETRAC** (bản chính thức của tác giả) | Video từ camera cố định ở đường (cầu vượt, phần lớn không phải giao lộ); có nhãn che khuất, truncation, thời tiết, ID xe; split train/test theo video có sẵn |
| 2026-11-23 | **Chỉ dùng UA-DETRAC**, không thêm dataset khác | Khớp nhất với phần Contents của proposal (benchmark 4 detector, xe nhỏ/che khuất; box do người gán, có nhãn che khuất). Đã cân nhắc FLUID/SinD (drone, có pha đèn, nhãn nhiều khả năng do máy sinh), TSBOW, MIO-TCD, AI City Track 1. **Giới hạn phải ghi trong paper:** không có cảnh nhìn trọn giao lộ, không có vạch/hướng đếm hay pha đèn, không có nhãn xe hai bánh; phần đếm xe/đèn sẽ phải tự định nghĩa vạch đếm trên video UA-DETRAC hoặc dùng mô phỏng |
| 2026-11-22 | Tải và giữ **toàn bộ frame** (không lấy mẫu khi tải) | ~10 GB là chấp nhận được; linh hoạt khi đổi tỉ lệ lấy mẫu hoặc chạy video liên tục cho đếm xe |
| 2026-11-22 | Data/checkpoint/output để **trong repo**, loại khỏi git bằng `.gitignore` | Không có thư mục người dùng trên `/mnt/extra_storage`; `/home` không có quota riêng |
| 2026-11-22 | EDA tính trên **toàn bộ nhãn XML**; việc lấy mẫu frame chỉ áp dụng cho tập train | Thống kê phản ánh đúng dataset; báo cáo so sánh phân bố trước/sau lấy mẫu |
| 2026-11-23 | **Quyết định dữ liệu v1 (D1–D8)**: 4 lớp; val = 8 video thuộc 6 nhóm cảnh; chỉ frame có XML, stride 10 cho train/val, test đầy đủ; xe nhỏ = ngưỡng COCO trên ảnh gốc (DETRAC là phụ); che khuất = tỷ lệ diện tích từ status 0/-1; ignore: eval bỏ detection và đánh dấu GT ≥ 50% là ignore, train tô xám vùng ignore; giữ box truncation > 0,5 | Người dùng giao agent tự chốt. Chi tiết và lý do: `docs/dataset.md` mục "Quyết định dữ liệu v1"; file máy đọc `configs/ua_detrac_split.json` |

## Quyết định còn mở

- Stride train chính thức (5 hay 10) — chốt theo ngân sách GPU sau lần chạy thử.
- Độ phân giải đầu vào cho benchmark (biến kiểm soát; xem `docs/dataset.md` EDA chi tiết mục 1).
- Phiên bản, backbone và kích thước cụ thể của bốn model tự triển khai; các phiên bản trong YAML hiện tại là tham khảo của adapter ban đầu.
- Deadline, số thành viên, yêu cầu nộp, mức tích hợp đếm xe/điều khiển đèn.

## Data hiện có

Tải bằng `bash scripts/download_ua_detrac.sh` (chạy từ thư mục gốc repo; log ở
`data/raw/download_ua_detrac.log`). Nguồn: https://sites.google.com/view/daweidu/projects/ua-detrac
(Google Drive chính thức). Các file zip đã được xoá sau khi giải nén và kiểm tra.

```text
data/raw/UA-DETRAC/                         (~9.9 GB, không commit)
├── DETRAC-Images/MVI_xxxxx/imgNNNNN.jpg    100 video, 140,131 frame (960x540)
├── DETRAC-Train-Annotations-XML/           60 file .xml (1 file / video)
└── DETRAC-Test-Annotations-XML/            40 file .xml (1 file / video)
```

Lưu ý: thư mục ảnh chứa cả video train lẫn test; dùng tên file XML để biết video
thuộc tập nào.

Cấu trúc trên ghi lại bản tải ban đầu. Bộ đọc hiện tại dùng cấu trúc Kaggle lồng
tên folder hai lần như `DATASET_STRUCTURE_VI.md`; xem `docs/ua_detrac_usage.md`
để truyền đúng folder tổng.

Cấu trúc XML (đã kiểm tra trên `MVI_20011.xml`):

- `<sequence name>` → `<sequence_attribute camera_state sence_weather>` (chú ý: `sence` là lỗi chính tả gốc).
- `<ignored_region>` → nhiều `<box left top width height>`: vùng có xe nhưng không gán nhãn.
- `<frame num density>` → `<target_list>` → `<target id>`:
  - `<box left top width height>` (pixel, góc trên trái + kích thước),
  - `<attribute orientation speed trajectory_length truncation_ratio vehicle_type>`,
  - `<occlusion>` → `<region_overlap ... occlusion_id occlusion_status>`: status 1 = xe này đang che xe khác (không bị che), 0 = bị xe khác che, -1 = bị nền che. Xem `docs/dataset.md`.

## Kế hoạch các bước

1. ✅ Chọn và tải dataset.
2. ⏳ Hiểu data:
   - 2.1 ✅ Audit toàn bộ XML và JPEG headers, xem overlay trên 9 frame train.
   - 2.2 ✅ EDA toàn bộ XML và mô phỏng train stride 10.
     Xem [notebook](../notebooks/ua_detrac_eda.ipynb) và [tóm tắt dữ liệu](dataset.md).
   - 2.2b ✅ Rà soát EDA: nghĩa occlusion_status, mức che, ignore theo toolkit, nhóm cảnh nháp.
   - 2.3 ✅ Chốt quy tắc dữ liệu v1 (D1–D8), nhóm cảnh và tập validation.
3. Chuyển định dạng sang COCO JSON + YOLO TXT bằng cùng một script/quy tắc; chạy thử YOLO end-to-end.
4. Train đủ 4 baseline theo protocol chung.
5. Phân tích lỗi xe nhỏ/che khuất → cải tiến → ablation.
6. Tracking/đếm xe và (nếu chốt) mô phỏng điều khiển đèn.
7. Viết báo cáo.

## Nhật ký

### 2026-12-03 (FCOS — kiến trúc đã duyệt)
- Người dùng duyệt phần kiến trúc và việc bỏ adapter thư viện, yêu cầu commit; chưa yêu cầu push hoặc triển khai phần tiếp theo.
- Sau review, người dùng yêu cầu bỏ adapter FCOS Torchvision: xóa `adapter.py`, bỏ export `FCOSAdapter` và đăng ký FCOS cũ. Giữ kiến trúc `FCOS` để dùng trực tiếp; chưa train/predict qua registry cho đến bước tích hợp loss/postprocess. Các adapter model khác giữ nguyên.
- Tái sử dụng ResNet50, FPN, FCOSHead và FCOS từ thư mục FCOS standalone của người dùng; giữ thuật toán và cách khởi tạo, rút gọn comment tiếng Anh và thêm type hints.
- `num_classes` là tham số bắt buộc, bỏ phụ thuộc config VOC 20 lớp. Backbone có tùy chọn ImageNet V1; mặc định khởi tạo ngẫu nhiên, FPN/head không dùng detector pretrained.
- Forward nhận tensor đã normalize và pad, trả ba nhánh class logits / khoảng cách pixel l/t/r/b / centerness logits cùng features P3–P7. Không thêm normalize/padding riêng.
- Chuyển `src/models/fcos.py` thành package chứa kiến trúc; registry không còn xây FCOS thư viện khi yêu cầu `architecture=fcos`.
- Chỉ kiểm tra forward/backward kiến trúc bằng tensor mẫu; chưa có loss detection, target assignment hoặc decode/NMS cho model mới. Chưa train dữ liệu thật/GPU.
- Kiểm tra: 9 test kiến trúc và toàn bộ 122 test pass trên CPU; Ruff pass. Lượt full suite đầu lỗi quyền truy cập thư mục temp mặc định Windows; chạy lại với `--basetemp=.test_tmp/<folder-moi>` đã pass. Test dùng một CPU thread để giảm chi phí tensor nhỏ.

### 2026-12-03 (commit và PR data/transform)
- Người dùng yêu cầu commit phần transform/augment còn lại, push nhánh `feat/ua-detrac-dataloader` và tạo PR vào `dev` với mô tả tiếng Anh bao quát toàn bộ thay đổi so với `dev`.
- Chia phần mới thành commit augment, tái sử dụng preprocessing ở model/inference và tài liệu. Bốn commit Dataset, DataLoader, preview và tài liệu trước đó được giữ nguyên.
- Kiểm tra trước khi xuất bản: 113 test pass; Ruff và whitespace pass. PR description tiếng Anh bao quát Dataset/XML, DataLoader/split, masking, transform/augment, normalization, preview, tài liệu và giới hạn kiểm chứng.
- Giới hạn kiểm chứng giữ nguyên: test JPEG/XML mẫu và model chạy offline tại local; người dùng tự chạy dữ liệu thật/GPU trên Kaggle/server.

### 2026-12-03 (bổ sung augment và công tắc — chờ review)
- Người dùng cho phép thực hiện toàn bộ phần mở rộng, chỉ giữ GaussianBlur và RandomGrayscale; bỏ đề xuất random resize, Gaussian noise và crop.
- Thêm hai phép mới trong cùng `src/data/transform.py`; ColorJitter có xác suất riêng. `augment_enabled` tắt toàn bộ augment, từng xác suất bằng 0 tắt riêng phép đó.
- Blur/grayscale/color chỉ đổi pixel, giữ nguyên target. Horizontal flip tiếp tục cập nhật box và ignore cùng ảnh; nhãn lớp và ID xe giữ nguyên.
- Pipeline chỉ gắn vào train. Masking ignore vẫn chạy sau augment, giữ giá trị 0.5; grayscale trả ảnh 3 kênh có thể chỉnh sửa để bước masking hoạt động.
- Cập nhật hướng dẫn YAML cho xác suất, mức làm mờ và công tắc chung. Thay đổi chưa commit.
- Kiểm tra: toàn bộ 113 test pass; Ruff và whitespace pass. Test bao gồm công tắc chung/từng phép, giữ nguyên nhãn, train-only và grayscale kết hợp masking ignore. Chưa chạy dữ liệu thật/GPU.

### 2026-12-03 (transform dùng chung — chờ review)
- Người dùng yêu cầu gom `Compose`, `ToTensor`, `Normalize` và augment vào một file `src/data/transform.py`, thay cho folder nhiều file.
- Dataset và inference tái sử dụng `ToTensor`; DETR bỏ phép normalize riêng, Torchvision thay callback normalize bằng lớp dùng chung và giữ resize/padding hiện tại.
- UA-DETRAC nhận chuỗi augment tùy chọn; loader chỉ gắn augment cho train qua `horizontal_flip_prob`, `brightness`, `contrast`, `saturation` (mặc định tắt).
- Lật ngang cập nhật box và vùng ignore; raw XML metadata giữ nguyên. Tô xám ignore sau augment màu để giữ đúng giá trị 0.5.
- Không đổi cách YOLO/Dummy nhận ảnh `[0, 1]`. Các adapter detector thư viện vẫn chỉ là khung ban đầu, sẽ được thay bằng model tự viết.
- Kiểm tra local: toàn bộ 96 test pass, gồm cả train/predict với Faster R-CNN và FCOS không tải weights, kiểm tra normalize một lần, augment/ignore và vòng chạy CLI. Ruff và kiểm tra whitespace pass; chưa chạy dataset thật/GPU. Thay đổi chưa commit.

### 2026-12-03 (UA-DETRAC — duyệt và chia commit)
- Người dùng duyệt phần data UA-DETRAC và yêu cầu commit thành các phần nhỏ theo chức năng: Dataset, DataLoader/registry, preview và tài liệu.
- Các commit code kèm test tương ứng; bản stage được kiểm tra độc lập trước khi commit.
- Dữ liệu thật vẫn do người dùng kiểm chứng trên Kaggle/server; không coi kiểm tra JPEG/XML mẫu ở local là kết quả chạy dữ liệu thật.

### 2026-12-03 (UA-DETRAC — phần 3)
- Thêm `scripts/preview_ua_detrac.py`: nhận folder tổng, chọn XML train/test, video, stride và số ảnh; xuất PNG với box, tên lớp, ID xe và viền vàng vùng ignore.
- `--mask-ignored` dùng chính Dataset để xem ảnh/box sau xử lý train; không thêm logic đọc XML hoặc masking riêng.
- Thêm `docs/ua_detrac_usage.md` và liên kết README: cấu trúc root, YAML data/loader, đọc một batch, preview và gọi từ notebook Kaggle.
- Kiểm tra local: 10 test preview pass, toàn bộ 73 test pass; `ruff check src tests scripts/preview_ua_detrac.py`, CLI `--help` và kiểm tra whitespace pass.
- Người dùng xác nhận dữ liệu thật ở Kaggle/server và sẽ tự chạy. Agent chỉ code và kiểm tra kỹ bằng JPEG/XML mẫu tại local; chưa xác nhận kết quả trên dữ liệu thật/GPU.

### 2026-12-03 (UA-DETRAC — refactor để review)
- Theo yêu cầu người dùng, tách `src/data/ua_detrac.py` thành package `src/data/ua_detrac/`.
- `dataset.py` chứa `UADetracDataset`; `dataloader.py` chứa split và builder; `utils.py` chứa đọc XML, cấu trúc annotation, xử lý box và metadata che khuất.
- `__init__.py` export hai điểm gọi cũ, giữ cách import qua `src.data.ua_detrac` cho registry và các test.
- Thêm docstring, comment theo bước xử lý và khoảng cách giữa các nhóm lệnh; giữ quy tắc dữ liệu hiện tại. Phần 3 vẫn chờ duyệt phần 2.
- Kiểm tra sau refactor: toàn bộ 63 test pass, `ruff check src tests` và kiểm tra whitespace pass. Test dùng dữ liệu mẫu; chưa kiểm chứng dataset thật/GPU/multiple workers.

### 2026-12-03 (UA-DETRAC — phần 2)
- Thêm stride theo số frame gốc (offset 1) và tùy chọn masking vào `UADetracDataset`.
- Khi bật `data.mask_ignored_on_train`, train tô vùng ignore bằng xám 0.5 và bỏ GT ≥ 50% diện tích trong hợp vùng ignore; lọc đồng bộ nhãn và metadata. Val/test giữ ảnh và nhãn gốc.
- Thêm `build_ua_detrac_loaders(config)`, đăng ký `ua_detrac` và export trong `src.data`.
- Chia train/val theo trọn nhóm cảnh trong split JSON, test theo XML test chính thức; kiểm tra mapping lớp, độ đầy đủ của split và video trùng giữa các tập. Stride/batch/worker lấy từ config thí nghiệm.
- Dùng `detection_collate`, hỗ trợ `ResumableBatchSampler`, seed riêng cho DataLoader và giữ batch cuối của val/test.
- Kiểm tra bằng JPEG/XML mẫu, gồm một bước train/evaluate qua giao diện chung. Chưa chạy dataset thật trên Linux/GPU; script overlay thuộc phần 3.

### 2026-12-03 (UA-DETRAC — phần 1)
- Thêm `UADetracDataset` theo tài liệu người dùng cung cấp `DATASET_STRUCTURE_VI.md`; giữ nguyên tài liệu này.
- Người dùng yêu cầu chỉ nhận đường dẫn folder tổng và dùng đúng cấu trúc Kaggle lồng tên hai lần; bỏ hàm dò layout và hỗ trợ layout phẳng. Chỉ lập chỉ mục frame có XML, sắp theo số frame gốc.
- Ảnh được giải mã khi lấy mẫu, trả RGB float32 `[0, 1]`; box được clip theo kích thước ảnh thật và giữ bản XYWH gốc cho các target còn hợp lệ.
- Giữ ID track, metadata motion/truncation, vùng ignore, vùng occlusion gốc và tính tỷ lệ che theo D5 hiện có. Không suy ra đơn vị speed, orientation hoặc FPS.
- Chưa áp dụng split validation/stride, masking train, dựng DataLoader hoặc đăng ký dataset; các bước này thuộc phần 2.
- Test dùng JPEG/XML mẫu tại máy Windows; chưa chạy trên toàn bộ dataset Kaggle trong đường dẫn Linux của tài liệu.

### 2026-12-03 (review khung code và định hướng model)
- Người dùng duyệt khung code và yêu cầu mở PR `feat/multi-model-framework -> dev`.
- Giữ `build_dataloaders(config)` làm điểm gọi chung, bỏ placeholder UA-DETRAC khỏi registry; chỉ đăng ký dataset khi có bộ nạp thật.
- Chốt tự triển khai Faster R-CNN, FCOS, DETR và YOLO từ đầu; các adapter thư viện hiện tại sẽ được thay thế trong các bước sau.

### 2026-12-02 (khung code đa mô hình & quy chuẩn Git)
- Tạo branch `dev` từ `main` và branch làm việc `feat/multi-model-framework` từ `dev`.
- Thêm [`CONTRIBUTING.md`](../CONTRIBUTING.md), PR template (`.github/pull_request_template.md`),
  `CLAUDE.md`, và [`docs/architecture_and_plan.md`](architecture_and_plan.md) (lộ trình chi tiết,
  đề xuất 4 mô hình baseline và phân tích khác biệt giữa dữ liệu video với ảnh tĩnh).
- Xây khung code đa mô hình trong `src/`:
  - `src/config/`: dataclass config phân tách + YAML presets (`configs/experiments/*.yaml`) + CLI override.
  - `src/data/`: hợp đồng chuẩn (`DetectionPrediction`, `TrainStepOutput`, `detection_collate`, `batch_images`),
    `ResumableBatchSampler`, `DummyDetectionDataset` và `DATASET_REGISTRY` (giữ slot `ua_detrac` cho PR dataset).
  - `src/models/`: `BaseDetectorAdapter`, `MODEL_REGISTRY`, adapters cho `dummy`, `faster_rcnn`, `fcos`, `detr`, `yolo`.
  - `src/training/`: `Trainer` chung (AMP + overflow skip, grad clip, `WarmupCosineLR`, atomic checkpoint/resume,
    `validation_pending`, `EarlyStopping`, `TrainingHistory` JSONL, first-N-iter timing report).
  - `src/evaluation/`: `DetectionEvaluator` (COCO `pycocotools` + pure-PyTorch fallback, lọc ignore D6,
    phân nhóm kích thước COCO/DETRAC D4 & che khuất D5) và `benchmark_detector` (latency/FPS/Params/VRAM).
  - `src/inference/` & `src/cli/`: các lệnh thống nhất `train`, `evaluate`, `benchmark`, `infer`.
- Thêm bộ test tự động trong `tests/` và cập nhật `pyproject.toml`, `.gitignore`, `README.md`, `AGENTS.md`.

### 2026-11-23 (chốt dữ liệu v1)
- Chạy lại toàn bộ từ đầu: dựng lại cache `data/raw/eda_cache/` (21 s), chạy notebook bằng nbconvert
  (khoảng 2,5 phút), không lỗi. Đối chiếu độc lập các số chính của "EDA chi tiết": khớp; sửa diễn đạt
  3 chỗ (quan hệ xe nhỏ–che nặng đảo chiều ở test, định nghĩa "xe đang dừng", IoU theo thời gian là của train).
- Dựng ảnh nền trung vị cho 100 video, nhóm 60 video train thành 19 nhóm cảnh; test không trùng cảnh train.
- Chọn validation bằng tìm kiếm tổ hợp trên nhóm cảnh; ghi `configs/ua_detrac_split.json`.
- Chốt D1–D8 trong `docs/dataset.md`, kèm bảng phân bố train/val/test sau khi chia.
- Rà soát thủ công thiếu nhãn trên 12 frame ngẫu nhiên: chỉ thấy vài xe ở mép ảnh chưa gán nhãn.
- Xoá output khỏi notebook trong repo (bản đang có output chứa ảnh dataset, khoảng 5 MB).

### 2026-11-23 (EDA chi tiết)
- Người dùng chốt chỉ dùng UA-DETRAC (xem bảng quyết định).
- Thêm `scripts/ua_detrac_tables.py`: bảng phẳng box/frame/video (cache parquet
  `data/raw/eda_cache/`, ngoài Git) và đo độ sáng theo video. Thêm `pandas`, `pyarrow` vào nhóm `eda`.
- Notebook thêm 12 mục phân tích chi tiết; kết quả tóm tắt ở `docs/dataset.md`, mục "EDA chi tiết".
  Chạy lại toàn bộ notebook không lỗi (khoảng 2,5 phút) bằng
  `uv run --group eda --with nbconvert jupyter nbconvert --to notebook --execute ...`
  (lệnh `jupyter nbconvert` mặc định trên lab2 gọi nhầm bản nbconvert cũ ngoài `.venv`).
- Việc chưa làm: rà soát thủ công thiếu nhãn trên mẫu frame ngẫu nhiên (mục 12 notebook) và ghi số liệu.

### 2026-11-23 (rà soát EDA)
- Tạo `.venv` bằng `uv sync --group eda` (có `uv.lock`); chạy lại toàn bộ notebook bằng
  nbconvert, không lỗi, số liệu khớp `docs/dataset.md`.
- Giải mã đầy đủ 140.131 JPEG: không ảnh hỏng (thêm CLI `scripts/audit_ua_detrac.py`).
- Tải toolkit chính thức vào `data/raw/UA-DETRAC/toolkit/`; đọc `dropDetections.m`.
- Phát hiện `occlusion_status` = 1 nghĩa là target đang che xe khác, không phải bị che.
  Sửa audit: mức che theo tỷ lệ diện tích (status 0/-1), nguồn che, kích thước theo
  ngưỡng DETRAC, tỷ lệ box nằm trong ignored region. Cập nhật notebook và `docs/dataset.md`.
- Diễn giải lại 1.879 JPEG thiếu XML: chủ yếu frame vắng xe, không phải thiếu nhãn.
- Lập nhóm cảnh nháp cho 60 video train để chia validation (chưa xác nhận).

### 2026-11-23
- Audit và EDA hoàn tất. Có 1.879 JPEG thiếu bản ghi XML. Đề xuất chọn frame
  theo XML cho detection, kiểm tra vùng ignore và clip box khi xuất nhãn.
- Dataset gốc được đọc tại chỗ. Notebook tạo ảnh khi chạy và không lưu ảnh
  trong bản Git. Các quyết định về split, ignore và sampling còn mở.

### 2026-11-22
- Chọn UA-DETRAC; viết `scripts/download_ua_detrac.sh`; tải đủ ảnh + nhãn XML train/test,
  kiểm tra zip không lỗi, giải nén, xoá zip.
- Tạo `.gitignore` (data/, runs/, outputs/, weights, .venv/) và thư mục `docs/`, `scripts/`.
- Cập nhật `AGENTS.md` mục 3–5 theo trạng thái mới.
- Commit `06c2777` và push lên `origin/main`. Git trên lab2 đã có user.name/email;
  push qua HTTPS dùng tài khoản GitHub đăng nhập trong VS Code (chưa có SSH key).
