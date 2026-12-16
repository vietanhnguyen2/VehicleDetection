# Handoff — tiến độ và bước tiếp theo

File này dành cho người/agent tiếp nhận công việc. Context chung, mục tiêu và
nguyên tắc nghiên cứu nằm trong [`AGENTS.md`](../AGENTS.md); file này chỉ ghi
**đã làm gì, đang ở đâu, làm gì tiếp**. Cập nhật mỗi khi xong một bước hoặc
chốt một quyết định (ghi ngày, mới nhất ở trên cùng trong phần Nhật ký).

## Trạng thái nhanh

- **Giai đoạn hiện tại:** DETR theo convention và `src/detectors/{local,reference}` đã merge vào `dev` (PR #18). Nhánh `refactor/faster-rcnn-convention` (PR #22) chuyển Faster R-CNN tự viết của người phụ trách vào codebase theo cùng convention, kèm config UA-DETRAC/SOICT và notebook Kaggle; xem `docs/faster_rcnn_usage.md`.
- **Registry dữ liệu:** `build_dataloaders(config)` đã hỗ trợ `dummy`, `ua_detrac` và `soict`; UA-DETRAC trả đủ bộ nạp train/val/test từ ảnh/XML, SOICT đọc COCO JSON (Roboflow export). UA-DETRAC nhận cả cấu trúc phẳng trên lab2 lẫn cấu trúc lồng trên Kaggle.
- **Transform dùng chung:** `src/data/transform.py` chứa chuyển tensor, compose, Resize, augment và Normalize. Dataset vẫn trả `[0, 1]`; FCOS và RetinaNet dùng chung `ResNetFPNDetector` (`Resize(min_size, max_size)` giữ tỉ lệ — giữ nguyên kích thước với preset 540×960 UA-DETRAC và 720×1280 SOICT — + `Normalize()` rồi padding theo batch, `predict()` quy đổi tọa độ box về ảnh gốc).
- **Triển khai mô hình:** tự viết cả bốn kiến trúc từ đầu; adapter thư viện hiện tại chỉ là khung tích hợp ban đầu, cần thay bằng model tự triển khai.
- **FCOS:** `models/fcos/` chỉ chứa kiến trúc; assignment/loss ở `training/fcos/`, postprocess ở `inference/fcos/`, ops ở `ops/`. `detectors/local/fcos.py` ghép các bước cho trainer/evaluator chung. Base/registry ở `detectors/`, detector tự viết ở `detectors/local/`, adapter thư viện ở `detectors/reference/`; dùng `from src.detectors import build_detector`. Đã verify và chia commit theo chức năng tại local; xem `docs/fcos_usage.md`.
- **Baseline DETR:** Trên UA-DETRAC thật, lượt lab2 dừng theo early stopping ở bước 12.000. mAP validation tốt nhất 0,0103%, chưa có kết quả đánh giá trên test.
- **RetinaNet (nhánh `feat/retinanet-from-scratch`, PR vào `dev`):** baseline bổ sung; model, anchor, matcher, loss, postprocess, detector, config UA-DETRAC/SOICT và notebook `notebooks/train_retinanet_kaggle.ipynb` đã xong và kiểm chứng trên CPU; chờ review rồi chạy Kaggle. Xem `docs/retinanet_usage.md`.
- **Việc tiếp theo:**
  0. Review PR RetinaNet, chạy `smoke_test` rồi train thật trên Kaggle (UA-DETRAC và SOICT).
  1. Người dùng review phần tích hợp train/predict FCOS và chạy thử dữ liệu thật trên Kaggle/server.
  2. Người dùng chạy thử loader và overlay trên dataset thật ở Kaggle/server; agent không cần tải dataset hoặc chạy dữ liệu thật tại local.
- **Đã được người dùng duyệt:** commit/push kiến trúc, tiếp tục train/predict, refactor toàn bộ theo cách tách chức năng, kiểm chứng cuối và tách commit theo ý nghĩa tại local (chưa yêu cầu push/PR).
- **Còn mở:** độ phân giải đầu vào / deadline / mức tích hợp đếm xe.

## Quyết định đã chốt

| Ngày | Quyết định | Lý do |
| --- | --- | --- |
| 2026-12-07 | **Hoàn tất UA-DETRAC trước**, sau đó mới chuyển sang SOICT hoặc dataset khác | Thứ tự triển khai và thí nghiệm do người dùng xác nhận |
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

### 2026-12-16 17:15 (+07:00) — Bổ sung cell đo tốc độ (FPS / Latency) & độ nặng mô hình (Params, GFLOPs, Weights MB, Peak VRAM) vào toàn bộ 9 notebook train
- **Việc đã làm & lý do:** Theo yêu cầu người dùng, thêm cell `benchmark` (`BENCHMARK_SOURCE`, role `vd_role="benchmark"`) ngay sau cell `eval` trong `scripts/build_kaggle_notebook.py` và rebuild toàn bộ **9 notebook train** (`5` bản trong `notebooks/original/` + `4` bản trong `notebooks/improved/`). Cell mới tái sử dụng đúng các hàm chuẩn của `src/evaluation/model_benchmark.py` (`count_parameters`, `measure_gflops`, `latency_stats`, `hardware_info`, `release_cuda_memory`) theo đúng giao thức so sánh của `benchmark_models_kaggle.ipynb` (`batch_size=1`, `FP32`, `cudnn.benchmark=True` tạm thời trên CUDA rồi khôi phục lại, đồng bộ CUDA trước/sau `model.predict`, loại trừ thời gian đọc ảnh từ đĩa, warmup 20 iter + đo trên tối đa 200 ảnh lấy mẫu đều từ split `test`/`val`, có chế độ rút gọn 3/4 khi `smoke_test=True`) và lưu kết quả đầy đủ vào `<OUTPUT_DIR>/efficiency_benchmark.json`. Không chỉnh sửa các file benchmark của đồng đội (`notebooks/benchmark_models_kaggle.ipynb`, `scripts/build_kaggle_benchmark_notebook.py`, `src/evaluation/model_benchmark.py`, `src/cli/compare.py`).
- **File đã sửa:** `scripts/build_kaggle_notebook.py`, 5 notebook trong `notebooks/original/`, 4 notebook trong `notebooks/improved/`, `tests/test_kaggle_notebook.py`, `docs/HANDOFF.md`.
- **Kiểm tra đã chạy:**
  - `scripts/build_kaggle_notebook.py --model all`: sinh lại thành công cả 9 notebook (143 cells, 121 embedded modules).
  - `ruff check src tests scripts`: pass (`All checks passed!`).
  - `git diff --check`: pass.
  - `pytest -v tests/test_kaggle_notebook.py`: **26 passed in 136.01s** (gồm chạy cô lập không checkout đủ **9/9 notebook** qua chuỗi `preflight -> train -> curves -> eval -> benchmark -> infer -> artifacts`, xác nhận xuất file `efficiency_benchmark.json` với `total_params > 0`, `weights_size_mb > 0`, `latency_mean_ms > 0`, `fps_mean > 0`).
  - **Chưa kiểm tra:** đo thực tế trên Kaggle GPU (CUDA VRAM `peak_vram_allocated_mb`/`peak_vram_reserved_mb` và độ trễ Tesla T4 thực tế; kiểm tra trên local chạy CPU nên các trường Peak VRAM trả `null`).
- **Quyết định đã chốt / Còn mở:** Chưa commit/push nhánh `feat/small-object-improvement` (chờ người dùng xác nhận).
- **Việc tiếp theo:** Người dùng duyệt (và yêu cầu commit/push nếu muốn), sau đó upload các notebook lên Kaggle để train và thu trực tiếp cả bảng mAP lẫn `efficiency_benchmark.json` trong cùng một phiên chạy.

### 2026-12-16 16:55 (+07:00) — Cài sẵn `SETTINGS` chạy ngay cho 4 notebook `notebooks/improved/` (`SOICT v2`, `15,000` iters)
- **Việc đã làm & lý do:** Theo yêu cầu người dùng, điền sẵn toàn bộ `SETTINGS` cho cả 4 notebook trong `notebooks/improved/` (`train_fcos_p2_kaggle.ipynb`, `train_retinanet_small_giou_kaggle.ipynb`, `train_faster_rcnn_small_nwd_kaggle.ipynb`, `train_yolo26m_small_nwd_kaggle.ipynb`) để upload lên Kaggle là bấm **Run All** train ngay: `dataset='soict'`, `soict_data_root='/kaggle/input/datasets/phamduccuong05/soict-camera-split/SOICT_HACKATHON_DATA_ver2'`, `output_dir='/kaggle/working/outputs/<exp>_soict_v2'`, `max_iterations=15000`, `validation_interval=1500`, `checkpoint_interval=1500`, `warmup_iters=500`, `early_stopping_patience=5`, `train/val/test_stride=None` (tự nhận `1/1/1` cho SOICT và `10/10/10` nếu đổi sang UA-DETRAC). Giữ nguyên 5 notebook trong `notebooks/original/`.
- **File đã sửa:** `scripts/build_kaggle_notebook.py`, 4 notebook trong `notebooks/improved/`, `tests/test_kaggle_notebook.py`, `docs/HANDOFF.md`.
- **Kiểm tra đã chạy:** `ruff check src tests scripts` pass, `git diff --check` pass, `pytest tests/test_kaggle_notebook.py -k "not isolated or _p2 or _small_"` đạt `21 passed` (gồm chạy cô lập đủ cả 4 notebook `improved/`). Chưa chạy train thực tế trên Kaggle GPU.
- **Quyết định đã chốt / Còn mở:** Chưa commit/push nhánh `feat/small-object-improvement`.
- **Việc tiếp theo:** Upload 4 notebook trong `notebooks/improved/` lên Kaggle (attach `soict-camera-split`, bật GPU + Internet) và bấm Run All; khi chạy thêm `train_fcos_p2_kaggle.ipynb` trên UA-DETRAC chỉ cần đổi `dataset='ua_detrac'` và `output_dir='/kaggle/working/outputs/exp02_fcos_p2_ua_detrac'`.

### 2026-12-16 16:40 (+07:00) — Triển khai 4 cải thiện vật thể nhỏ, tách `notebooks/original/` & `notebooks/improved/` và script chụp case khó (nhánh `feat/small-object-improvement`)
- **Việc đã làm & lý do:** Từ phân tích bảng benchmark Tesla T4 (`AP_small` là nút thắt lớn nhất ở cả UA-DETRAC `0.123–0.184` và SOICT v1 `0.195–0.244`), tạo nhánh `feat/small-object-improvement` từ `dev` (`dc2ea4c`) và triển khai 4 tổ hợp cải thiện bổ trợ nhau (100% tương thích ngược khi giữ mặc định) cho 4 model để chạy song song trên `SOICT_HACKATHON_DATA_ver2` (và chạy thêm `FCOS P2–P6` trên UA-DETRAC):
  1. **Run 1 — `FCOS P2–P6`:** thêm cờ `use_p2=True` vào `FPN` (`src/models/backbones/fpn.py`), `FCOS`, `FCOSHead`, `TargetAssigner` (`regression_ranges` bắt đầu `(0, 32)` trên `P2` stride 4, giữ nguyên `center_sampling_radius=1.5`), `FCOSLoss`, `FCOSPostProcessor` và `FCOSDetector`.
  2. **Run 2 — `RetinaNet Small-Anchor + GIoU`:** thêm preset `anchor_base_sizes=[16, 32, 64, 128, 256]` + `box_loss=giou` (0% tăng latency/VRAM).
  3. **Run 3 — `Faster R-CNN Small-Anchor + GIoU/NWD + Multi-Scale`:** thêm `nwd_loss_xyxy` trong `src/ops/losses.py`, hỗ trợ `roi_box_loss="giou"|"giou_nwd"` trong `RoIBoxLoss` & `FasterRCNNDetector`, kết hợp `anchor_preset="small"` và `RandomScaleCrop` đa tỉ lệ (`[0.8, 1.25]`, `p=0.5`, 0% tăng latency/VRAM).
  4. **Run 4 — `YOLO26m CIoU/NWD + Multi-Scale`:** thêm `nwd_weight`/`nwd_constant` vào `src/training/yolo26m/loss.py` & `YOLO26mAdapter` (giữ nguyên kiến trúc `P3–P5`, 0% tăng latency/VRAM) + `RandomScaleCrop` trong `src/data/transform.py`, `src/config/data.py`, `src/data/{soict,ua_detrac}/dataloader.py`.
  5. **Tổ chức notebook & trực quan hóa lỗi:** nâng cấp `scripts/build_kaggle_notebook.py` (`--model original|improved|all`), chuyển 5 notebook gốc vào `notebooks/original/` và sinh 4 notebook cải thiện vào `notebooks/improved/` (mặc định `dataset="soict"`, sẵn sàng Run All); thêm `scripts/visualize_small_object_cases.py` để tự động lọc và xuất ảnh so sánh 3 khung (GT | Baseline | Improved + ô zoom-in). Không sửa `notebooks/benchmark_models_kaggle.ipynb` (để đồng đội phụ trách benchmark rebuild khi cần).
- **File đã tạo/sửa:**
  - Code lõi: `src/ops/losses.py`, `src/config/data.py`, `src/data/transform.py`, `src/data/{soict,ua_detrac}/dataloader.py`, `src/models/backbones/fpn.py`, `src/models/fcos/{fcos,head}.py`, `src/training/fcos/{target_assignment,loss}.py`, `src/inference/fcos/postprocess.py`, `src/detectors/local/{fcos,faster_rcnn,yolo26m}.py`, `src/training/faster_rcnn/loss.py`, `src/training/yolo26m/loss.py`.
  - Presets YAML (8 file mới): `configs/experiments/{fcos_r50_fpn_p2,retinanet_r50_fpn_small_giou,yolo26m_small_nwd}{,_soict}.yaml`, `configs/experiments/faster_rcnn_r50_fpn_small_nwd_{ua_detrac,soict}.yaml`.
  - Builder, notebooks & scripts: `scripts/build_kaggle_notebook.py`, `scripts/visualize_small_object_cases.py`, `notebooks/original/train_{fcos,retinanet,faster_rcnn,detr,yolo26m}_kaggle.ipynb`, `notebooks/improved/train_{fcos_p2,retinanet_small_giou,faster_rcnn_small_nwd,yolo26m_small_nwd}_kaggle.ipynb`.
  - Tests & docs: `tests/test_small_object_improvements.py`, `tests/test_config.py`, `tests/test_kaggle_notebook.py`, `docs/HANDOFF.md`.
- **Kiểm tra đã chạy:**
  - `ruff check src tests scripts`: pass (`All checks passed!`).
  - `git diff --check`: pass.
  - `pytest` (tổng hợp toàn bộ repo trừ `test_benchmark_notebook.py`): **toàn bộ 347 test pass, 3 skip** (trong lượt đầu 345 pass + 2 fail do hết dung lượng ổ đĩa ở `.test_tmp/`; sau khi dọn `.test_tmp/` giải phóng 40.86 GB, chạy lại `tests/test_retinanet_detector.py` & `tests/test_yolo26m.py` đạt `13 passed, 3 skipped`). Đã chạy kiểm chứng cô lập không checkout (train 2 iter + eval best/last/test + infer) cho đủ **9/9 notebook** (`5 original + 4 improved`).
  - **Chưa kiểm tra:** `tests/test_benchmark_notebook.py` (cố ý chưa rebuild `notebooks/benchmark_models_kaggle.ipynb` để không đụng phần đồng đội), chưa train thực tế trên Kaggle GPU/AMP hay đo độ hội tụ & mức tăng `AP_small` thực nghiệm trên `SOICT_HACKATHON_DATA_ver2` / `UA-DETRAC`.
- **Quyết định đã chốt / Còn mở:** Giữ nguyên `center_sampling_radius=1.5` cho `FCOS P2–P6`; không áp dụng `P2` cho `YOLO26m`; chưa commit/push nhánh `feat/small-object-improvement` (chờ người dùng duyệt).
- **Việc tiếp theo:** Người dùng chạy 4 notebook trong `notebooks/improved/` trên `SOICT_HACKATHON_DATA_ver2` (và chạy thêm `train_fcos_p2_kaggle.ipynb` trên `UA-DETRAC`), rồi dùng `scripts/visualize_small_object_cases.py` chụp ảnh so sánh các case khó vật thể nhỏ cho báo cáo.

### 2026-12-16 (benchmark đủ 8 run trên code hiện tại, nhánh `feat/benchmark-all-models`)
- Người dùng yêu cầu build benchmark sau khi Faster R-CNN vào `dev` (PR #22). Chuyển phần benchmark chưa commit trên `feat/model-benchmark` sang nhánh mới từ `dev`: `--devices` (một tiến trình con mỗi GPU, chia run xoay vòng theo dataset), `--run-name`, `--cudnn-benchmark`, notebook `devices="auto"`, bảng 8 run trong `docs/benchmark_usage.md`, test cho run YOLO26m và Faster R-CNN local.
- Phần `evaluation.score_thresh` trùng với fix đã có trên `dev` (844f117); giữ bản của `dev`.
- Kiểm chứng trên CPU: cả 8 `best_weights.pth` thật (`result/kaggle_models/`, không commit) nạp strict qua `benchmark_overrides` vào code hiện tại. Với weight thật, Faster R-CNN bản mới (PR #22) cho prediction trùng bản gốc (box lệch ≤ 6e-5 px, label giống hệt).
- Lượt chạy Kaggle ngày 2026-12-14 (T4 ×2, code trên `feat/model-benchmark`) đã có bảng 8 run ở `result/benchmark_kaggle_2026-12-14/` (không commit). Chưa chạy lại notebook build từ nhánh này trên Kaggle. Latency FCOS/RetinaNet trong bảng đó đo với NMS cũ (`src.ops.boxes.batched_nms` chạy trên CPU); sau 9ed96bf hai model dùng `torchvision.ops.batched_nms`, nên cần chạy lại benchmark để có số latency công bằng.
- Đã merge `dev` (9ed96bf) và build lại notebook benchmark cùng các notebook train để nhúng hậu xử lý NMS mới.

### 2026-12-16 12:10 (+07:00) — Đồng bộ `torchvision.ops.batched_nms` cho FCOS & RetinaNet trên `dev` (chỉ sửa file `.py`, chưa rebuild notebook)
- **Việc đã làm & lý do:** Sau khi phân tích bảng benchmark Tesla T4 (nơi FCOS/RetinaNet chạy chậm hơn Faster R-CNN dù GFLOPs nhỏ hơn vì `src.ops.boxes.batched_nms` copy box sang CPU chạy vòng lặp Python còn Faster R-CNN dùng `torchvision.ops.batched_nms` C++/CUDA), người dùng chốt chuyển hậu xử lý NMS của FCOS và RetinaNet sang `torchvision.ops.batched_nms` để so sánh latency/FPS công bằng giữa các kiến trúc mà không cần train lại model. Bản NMS thuần PyTorch tham chiếu trong `src/ops/boxes.py` vẫn giữ nguyên. Theo yêu cầu người dùng, chỉ sửa các file `.py` và không đụng file benchmark hay `.ipynb` (phần rebuild benchmark notebook giao đồng đội).
- **File đã sửa:** `src/inference/fcos/postprocess.py`, `src/inference/retinanet/postprocess.py`, `tests/test_fcos_postprocess.py` (thêm test đối chiếu `src.ops.boxes.batched_nms` khớp `torchvision.ops.batched_nms`), `docs/HANDOFF.md`.
- **Kiểm tra đã chạy:**
  - `ruff check src tests scripts`: pass (`All checks passed!`).
  - `git diff --check`: pass.
  - `pytest -q --ignore=tests/test_kaggle_notebook.py --ignore=tests/test_benchmark_notebook.py`: **`296 passed, 3 skipped`** (3 test skip ở `tests/test_yolo26m.py` do local thiếu `ultralytics` / `weights/yolo26m.pt`).
  - **Chưa kiểm tra:** Chưa chạy `test_kaggle_notebook.py` và `test_benchmark_notebook.py` (cố ý không rebuild các file `.ipynb` theo yêu cầu người dùng — các notebook nhúng `src/` sẽ cần được rebuild lại bằng `scripts/build_kaggle_notebook.py --model all` và `scripts/build_kaggle_benchmark_notebook.py` khi muốn đồng bộ code mới vào notebook); chưa đo lại latency thật trên GPU Tesla T4.
- **Quyết định đã chốt / Còn mở:** Chờ người dùng xác nhận commit/push (và có muốn rebuild riêng các notebook `train_*.ipynb` không, vẫn giữ nguyên không đụng `benchmark_models_kaggle.ipynb`), sau đó sang Phần 2: chốt phương án cải thiện vật thể nhỏ.
- **Việc tiếp theo:** Commit/push thay đổi `.py` để đồng đội pull về rebuild `benchmark_models_kaggle.ipynb` và đo lại tốc độ FCOS/RetinaNet; tiếp tục chọn và triển khai phương án cải thiện `AP_small`.

### 2026-12-16 11:50 (+07:00) — Viết lại `README.md` bằng tiếng Anh trên `dev` (sau PR #22 Faster R-CNN)
- **Việc đã làm & lý do:** Đồng bộ `dev` lên `e338d66` (gồm PR #22 Faster R-CNN tự viết từ đầu), viết lại toàn bộ `README.md` sang tiếng Anh theo đúng thứ tự người dùng duyệt: **Problem Statement → Proposed Solution → Datasets & Evaluation Protocol (UA-DETRAC, SOICT v1 seen-camera & `SOICT_HACKATHON_DATA_ver2` unseen-camera) → Models (đủ cả 5 detector tự viết từ đầu: Faster R-CNN, FCOS, RetinaNet, DETR, YOLO26m + reference adapters) → Results (khung bảng chuẩn đánh dấu `TBD` chờ số liệu thực nghiệm) → How to Run (5 notebook Kaggle độc lập, benchmark notebook, local CLI, Web GUI demo, tests & docs)**.
- **File đã sửa:** `README.md`, `docs/HANDOFF.md`.
- **Kiểm tra đã chạy:** Kiểm tra tự động toàn bộ 40 liên kết nội bộ trong `README.md` (0 broken links) và `git diff --check` pass. Chưa chạy lại `pytest` cho commit tài liệu này.
- **Quyết định đã chốt / Còn mở:** Commit và push thẳng lên `dev` theo yêu cầu người dùng; bảng kết quả thực nghiệm (mAP/AP50/AP_S/FPS/Latency) sẽ được điền vào mục 5 (`Results`) khi người dùng gửi bảng tổng hợp từ Kaggle.
- **Việc tiếp theo:** Kiểm tra notebook `train_faster_rcnn_kaggle.ipynb` cho `SOICT_HACKATHON_DATA_ver2`, chạy các lượt benchmark/chẩn đoán leakage trên Kaggle, rồi điền bảng số liệu thực nghiệm thật vào `README.md` và `DL-bc/main.tex`.

### 2026-12-16 (Faster R-CNN vào codebase, nhánh `refactor/faster-rcnn-convention`)
- Người dùng yêu cầu chuyển Faster R-CNN tự viết (code chưa commit của người phụ trách) vào codebase theo convention FCOS/RetinaNet/DETR.
- Kiến trúc ở `models/faster_rcnn/` (`FasterRCNN`, `RPNHead`, `RoIHead`); matching/sampling/loss ở `training/faster_rcnn/`; proposal và postprocess ở `inference/faster_rcnn/`; anchor/box coder dùng `ops/anchors.py` của RetinaNet; `clip_boxes_to_image`/`usable_boxes` vào `ops/boxes.py`. ResNet50 dùng chung thêm `norm_layer` và `return_c2` (state_dict FCOS/RetinaNet/DETR không đổi).
- `FasterRCNNDetector` kế thừa `ResNetFPNDetector`, đóng băng stage/BN qua base thay vì `ResNet50.configure_finetuning`. Registry `faster_rcnn`: `resnet50_fpn_local`/`resnet50_fpn_gn_scratch` → bản tự viết, biến thể khác → adapter Torchvision tham chiếu.
- Tên biến thể local và `is_local_detector` chuyển vào `detectors/local/variants.py`, dùng cho predictor và `cli.train --resume` (trước đây resume DETR local vẫn tải ImageNet).
- Config `faster_rcnn_r50_fpn_imagenet_{ua_detrac,soict}.yaml` giữ nguyên của người phụ trách. Notebook `notebooks/train_faster_rcnn_kaggle.ipynb` theo builder chung sau PR #20: LR 0,005; lịch train và warmup lấy theo YAML của dataset đang chọn (builder thêm `warmup_iters = None` → YAML); stride tự chọn như các notebook khác (UA-DETRAC 10/10/10, khác stride 5 trong YAML).
- Kiểm chứng khớp bản gốc trên cùng input và seed (3 cấu hình): khởi tạo, `requires_grad`, chế độ norm, loss khớp; gradient lệch tương đối tối đa 4,1e-6; box và proposal lệch tối đa 6e-5 px; khóa state_dict giữ nguyên. Chỉ kiểm tra CPU với dữ liệu giả.

### 2026-12-16 11:35 (+07:00) — Đồng bộ 4 notebook Kaggle độc lập (`FCOS`, `RetinaNet`, `DETR`, `YOLO26m`) & hỗ trợ an toàn `SOICT_HACKATHON_DATA_ver2` (nhánh `feat/soict-v2-camera-split`)
- **Việc đã làm & lý do:**
  1. Kiểm tra rò rỉ dữ liệu trên `SOICT_Hackathon_Data` (6.892 ảnh, 99.068 box, 1280×720): bản Roboflow `soict2024 v2` chia ngẫu nhiên theo frame trên cả 7 camera (`cam_01, 02, 04, 06, 07, 09, 10`), khiến 80,8–88,5% ảnh `valid` và 65,0–73,8% ảnh `test` cách ảnh `train` cùng camera 1 frame (100% ≤ 5 frame), trong đó `cam_01` (ngày) và `cam_02` (đêm) là cùng 1 góc camera (`r = 0,83`). Đã dựng bộ dữ liệu tách cảnh cục bộ ngoài Git `SOICT_HACKATHON_DATA_ver2` (`4/1/1`: `train` = `cam_01/02/04/09/10` 4.892 ảnh, `valid` = `cam_06` 1.000 ảnh, `test` = `cam_07` 1.000 ảnh) cho thí nghiệm chẩn đoán leakage (Phương án 2).
  2. Đồng bộ nhánh lên `origin/dev` mới nhất (`0bc2398`, sau PR #17/#18 cho DETR) và chuẩn hóa builder `scripts/build_kaggle_notebook.py` cho đủ cả 4 detector tự viết (`fcos`, `retinanet`, `detr`, `yolo26m`):
     - Thêm preset `configs/experiments/yolo26m_soict.yaml` (SOICT 4 lớp, `1280×720`, stride `1/1/1`, `MuSGD`, `24,000` iters, `val/ckpt=2,000`, `patience=10`).
     - Mặc định `train_stride/val_stride/test_stride = None` → tự chọn `10/10/10` cho `ua_detrac` và `1/1/1` cho `soict` (khắc phục rủi ro mất 90% ảnh khi đổi sang SOICT).
     - Mặc định `output_dir = None`, `run_name = None` → tự sinh theo `experiment_id` của dataset đang chọn; mặc định `soict_data_root = None` → tự nhận diện bộ SOICT duy nhất trong `/kaggle/input` và báo lỗi dừng ngay nếu gắn từ 2 bộ SOICT trở lên (tránh lẫn v1 và v2).
     - Hỗ trợ `yolo26m` trong builder chung (tự cài `ultralytics` `--no-deps` từ wheel gắn kèm hoặc PyPI vào `/tmp` cho `MuSGD`/`torch_safe_load`, tự tìm hoặc tải + kiểm tra SHA-256 cho `yolo26m.pt` và bỏ qua khi resume/`pretrained_backbone=False`), thay bản `notebooks/train_yolo26m_kaggle.ipynb` thủ công cũ; hỗ trợ cả cấu trúc UA-DETRAC phẳng lẫn lồng trong `is_valid_ua_detrac_root`.
- **File đã tạo/sửa:** `configs/experiments/yolo26m_soict.yaml`, `scripts/build_kaggle_notebook.py`, `notebooks/train_fcos_kaggle.ipynb`, `notebooks/train_retinanet_kaggle.ipynb`, `notebooks/train_detr_kaggle.ipynb`, `notebooks/train_yolo26m_kaggle.ipynb`, `tests/test_config.py`, `tests/test_kaggle_notebook.py`, `.gitignore` (thêm `/SOICT_HACKATHON_DATA_ver2/` và `/SOICT_HACKATHON_DATA_ver2.zip`), `docs/HANDOFF.md`. Không sửa code `src/` và không làm lệch `notebooks/benchmark_models_kaggle.ipynb`.
- **Kiểm tra đã chạy:**
  - `ruff check src tests scripts`: pass (`All checks passed!`).
  - `git diff --check`: pass.
  - `pytest -q --basetemp=.test_tmp/synced_full_verify`: **`295 passed, 3 skipped`** (gồm kiểm thử DETR, kiểm thử auto-stride/multi-SOICT guard cho cả 4 model, `test_benchmark_notebook.py`, và chạy cô lập không checkout 2 iter train + eval best/last/test + infer trên CPU cho cả 4 notebook `fcos`/`retinanet`/`detr`/`yolo26m`; 3 test skip nằm ở `tests/test_yolo26m.py` do local không cài `ultralytics` và không có `weights/yolo26m.pt`).
  - Kiểm chứng `SOICT_HACKATHON_DATA_ver2` (local ngoài Git) bằng `pycocotools.coco.COCO` và `build_dataloaders`: đủ 6.892 ảnh / 99.068 box, 0 trùng camera giữa các split.
  - **Chưa kiểm tra:** Chưa chạy thực tế trên Kaggle GPU/CUDA AMP, chưa kiểm chứng bước tải/cài `ultralytics` (`MuSGD`) và tải `yolo26m.pt` trên mạng Kaggle, và chưa train hội tụ trên `SOICT_HACKATHON_DATA_ver2`.
- **Quyết định đã chốt / Còn mở:** Chốt bộ 4 notebook train sinh từ 1 builder chung theo convention `dev`, giữ nguyên recipe của DETR (`adamw`, `lr=1e-4`, `20k` iters) và FCOS/RetinaNet (`sgd`, `lr=5e-3`, `15k` iters); mở PR vào `dev`.
- **Việc tiếp theo:** Review & merge PR vào `dev`, chạy lượt chẩn đoán leakage trên Kaggle với `SOICT_HACKATHON_DATA_ver2` (`SETTINGS["dataset"] = "soict"`), sau đó cập nhật kết quả audit SOICT và chẩn đoán leakage vào báo cáo `DL-bc/main.tex`.

### 2026-12-16 (DETR theo convention FCOS/RetinaNet, nhánh `refactor/detr-convention`)
- Người dùng yêu cầu refactor DETR theo convention của FCOS/RetinaNet sau khi merge PR #17.
- Tách `training/detr/` (`HungarianMatcher`, `DETRLoss`), `inference/detr/postprocess.py` (`DETRPostProcessor`); đổi box và GIoU chuyển vào `ops/boxes.py`, GIoU loss dùng `ops/losses.py`; `batch_images_with_mask` trong `data/collate.py`; tiền xử lý dùng `Resize`/`Normalize` chung.
- Đóng băng stage/BatchNorm chuyển từ model lên detector qua base mới `ResNetBackboneDetector` (dùng chung với `ResNetFPNDetector`); DETR mặc định train 3 stage và đóng băng BN như trước. Adapter Hugging Face tách sang `detectors/reference/detr_hf.py`.
- Sắp xếp lại `src/detectors/` theo yêu cầu người dùng: `local/` chứa detector tự viết (FCOS, RetinaNet, DETR, YOLO26m) và base ResNet (`local/resnet.py`, gộp `resnet_backbone.py` + `resnet_fpn.py`); `reference/` chứa adapter Torchvision/Hugging Face/Ultralytics. Tên registry và `from src.detectors import ...` giữ nguyên; chỉ đổi đường import nội bộ.
- Thêm `configs/experiments/detr_r50_soict.yaml` (model/recipe như bản UA-DETRAC, dữ liệu theo config SOICT của RetinaNet, chưa tune) và notebook `notebooks/train_detr_kaggle.ipynb` (LR 1e-4, 20.000 iteration).
- Kiểm chứng không đổi hành vi bằng so sánh trước/sau trên cùng input và seed (R50 trainable 3 và 0, DC5 trainable 5): khởi tạo, `requires_grad`, chế độ BN, loss và prediction khớp; gradient lệch tương đối tối đa 2,6e-6 do GIoU loss đổi implementation; state_dict giữ nguyên. Chỉ kiểm tra trên CPU, chưa train lại trên dữ liệu thật.
- Khác biệt nhỏ còn lại: resize lấy kích thước bằng `int()` như `Resize` dùng chung thay vì `round()`; chỉ ảnh hưởng khi ảnh cần resize và kích thước lẻ (preset 540×960 và 720×1280 không resize).

### 2026-12-13 (benchmark mô hình đã train)
- Người dùng đặt kết quả train FCOS/RetinaNet (UA-DETRAC và SOICT) trong `result/` (không commit) và cần bảng mAP@0.5, số tham số, thời gian suy luận trung bình mỗi ảnh (kèm p50/p99, FPS) cho mọi mô hình, chạy trên Kaggle.
- Thêm `src/evaluation/model_benchmark.py` và CLI `src/cli/compare.py`: tìm run theo `resolved_config.json` + `checkpoints/best_weights.pth`, đánh giá batch size 1 và đo giờ từng ảnh trong cùng lượt; GFLOPs, peak VRAM; mỗi lần một mô hình, lỗi OOM của một mô hình không dừng các mô hình khác.
- Thêm `scripts/build_kaggle_benchmark_notebook.py` → `notebooks/benchmark_models_kaggle.ipynb`; tách `LOADER_CORE_SOURCE` trong builder notebook train (nội dung notebook train không đổi ngoài manifest module mới). Hướng dẫn: `docs/benchmark_usage.md`.
- Kiểm chứng tại local (CPU, không có dataset thật): chạy notebook bằng nbconvert với weight thật FCOS/RetinaNet SOICT trên ảnh giả 1280×720 — nạp weight strict OK, 36.25M/36.39M tham số; run UA-DETRAC báo lỗi đúng khi thiếu dataset. Chưa chạy trên GPU/dataset thật.

### 2026-12-07 (RetinaNet — triển khai và kiểm chứng CPU, chờ review)
- Người dùng phụ trách train RetinaNet trên Kaggle (UA-DETRAC `bratjay/ua-detrac-orig` và SOICT `phamduccuong05/soict-hackathon-coco`), mỗi model một notebook, đổi dataset qua `SETTINGS`. Người dùng duyệt 4 quyết định: (1) chuyển ResNet50/FPN sang `src/models/backbones/`; (2) smooth L1 mặc định, đổi được sang L1/GIoU; (3) recipe train giữ y FCOS, anchor mặc định theo paper; (4) tổng quát builder notebook.
- Người dùng xác nhận RetinaNet là baseline bổ sung, không thay kiến trúc nào trong proposal; yêu cầu chia commit theo chức năng, push và mở PR vào `dev`.
- Thêm `src/ops/losses.py` (focal loss dùng chung với FCOS, GIoU XYXY) và `detectors/resnet_fpn.py` (resize/normalize/pad và đóng băng stage/BN dùng chung). FCOS chỉ đổi đường import và lớp cha; toàn bộ test FCOS pass.
- `scripts/build_kaggle_notebook.py --model fcos|retinanet|all`; `build_fcos_kaggle_notebook.py` giữ lại làm wrapper. Notebook FCOS build lại: mọi cell ngoài module nhúng giống hệt bản trước.
- Đối chiếu Torchvision 0.29.2 (chỉ trong test): anchor khớp tuyệt đối; box coder, matcher, focal loss, L1/smooth L1/GIoU loss (batch 1) và postprocess khớp. Khác biệt có chủ đích: stride danh nghĩa cho P6/P7, chuẩn hóa loss theo batch, β smooth L1 = 1/9 (Torchvision β=1.0), bỏ box diện tích 0 sau clip.
- Kiểm tra: 238 test pass, 1 skip có sẵn (thiếu dữ liệu SOICT local), gồm chạy notebook RetinaNet/FCOS ở môi trường cô lập; `ruff check src tests scripts` và `git diff --check` pass; CLI train 4 iteration trên dữ liệu giả. Dùng venv tạm torch 2.15.0+cpu vì `uv sync` bản CUDA quá chậm. Chưa chạy dữ liệu thật, GPU/AMP hay đánh giá hội tụ.
### 2026-12-13 (GUI demo đèn giao thông, nhánh `feat/traffic-logic` + `feat/traffic-ui`)
- `feat/traffic-logic` (từ `dev`): chỉ logic tính chu kỳ (`src/traffic/`). `feat/traffic-ui` (từ nhánh logic): GUI.
  Chạy với YOLO26m đã train cần thêm code từ `feat/yolo26m-from-scratch`; demo `--mock` không cần.
- Thêm `src/traffic/` (tính chu kỳ 2 pha từ số xe) và `src/gui/`
  (server HTTP stdlib + trang tĩnh bố cục dấu cộng). Hướng dẫn chạy: README mục "Demo GUI".
- Model nạp qua `DetectorPredictor.from_config` nên dùng được mọi detector trong registry.
- Weights: Kaggle dataset `ghosteater1311/yolo26m-musgd`, file `yolo26m-ua-detrac-musgd.pth`
  (tải về `checkpoints/`, ngoài Git). Nạp strict thành công; Mac MPS ~0,063 s/frame 960×540.
- Frame demo: tải mẫu từ Kaggle `bratjay/ua-detrac-orig` vào `data/demo/` (mỗi 4 frame lấy 1, nên `--fps 6.25`).
- Đã chạy GUI (bản logic cũ theo từng frame) với weights thật trên MVI_40701 (13 xe → xanh 36 s). Chưa đánh giá
  chất lượng detector; demo không phải bằng chứng đèn thích ứng tốt hơn đèn chu kỳ cố định.
- Đổi demo thành **một chu kỳ**: chạy model trên 4 video → số xe TB mỗi frame từng hướng → `plan_cycle()`
  tính xanh/vàng/đỏ cho chu kỳ tiếp theo → trang chạy chu kỳ đó một lần → phát lại video có box
  rồi hiện bảng số xe TB. Bỏ bộ điều khiển mô phỏng theo từng frame.
  Trang không còn form cấu hình; thông số lấy từ tham số dòng lệnh của server.
- Thêm chế độ `--mock` (`src/gui/mock.py`): frame tổng hợp + detector giả phát lại box, để demo chạy
  không cần dataset/weights; model thật gắn vào sau qua `--config/--weights`.
- Còn mở: số xe hiện là "số xe trong khung hình", chưa có tracking/đếm qua vạch; chưa có mô phỏng
  để so với đèn chu kỳ cố định.
### 2026-12-14 (Kiểm chứng YOLO26m tại `bbd1b2a`)
- [Báo cáo kiểm chứng](yolo_verification.md) ghi kết quả 7 test YOLO26m, hai bước MuSGD có resume và kiểm tra CLI trên mẫu UA-DETRAC, SOICT. Chưa đánh giá GPU hoặc dữ liệu thật.
- Đã tái hiện hai trường hợp cần lưu ý khi mọi CIoU của các ứng viên cùng bằng 0 sau khi chặn âm và khi đổi riêng `model.detections_per_img`. Giữ nguyên code, giới hạn 100 và cấu hình train.

### 2026-12-13 (YOLO26m dùng backbone pretrained)
- [Preset YOLO26m](../configs/experiments/yolo26m.yaml) nạp các lớp 0–10 từ `weights/yolo26m.pt` chính thức của Ultralytics. [Bộ nạp](../src/models/yolo26m/pretrained_backbone.py) kiểm tra SHA-256. Backbone tiếp tục học, neck và head giữ nguyên cách khởi tạo.
- Đã kiểm tra trên CPU với dữ liệu mẫu, đối chiếu P3–P5, chạy một bước MuSGD và nạp lại checkpoint khi thiếu file COCO. Chưa đo mAP trên UA-DETRAC thật. Xem [hướng dẫn](yolo_usage.md) và [notebook Kaggle](../notebooks/train_yolo26m_kaggle.ipynb).

### 2026-12-12 (YOLO26m trên nhánh `feat/yolo26m-from-scratch`)
- [Preset YOLO26m](../configs/experiments/yolo26m.yaml) dùng MuSGD, ProgLoss theo bước cập nhật thành công, BatchNorm mới và ngưỡng confidence riêng cho đánh giá (0.001) và suy luận (0.25). Giữ giới hạn 100 detection/ảnh.
- Kiểm tra bằng dữ liệu mẫu trên CPU gồm hai bước MuSGD, lưu và nạp lại checkpoint giữa hai bước, đánh giá và suy luận. Cấu hình mới cần chạy riêng trên UA-DETRAC thật. Xem [hướng dẫn](yolo_usage.md).

### 2026-12-07 (DETR gốc trên UA-DETRAC)

- Thêm biến thể local `model.variant=resnet50_dc5`. Tầng cuối của ResNet-50 dùng dilation để giữ C5 ở stride 16 và nạp được cùng weights ImageNet. Trên ảnh UA-DETRAC gốc 960×540, kiểm tra CPU cho C5 34×60 và đầu ra C5 khớp từng giá trị với ResNet-50 dilated của Torchvision dùng cùng weights. Lượt DC5 dùng batch 16, 30.000 bước, AdamW với LR detector `2e-4` và LR backbone `1e-5`, tắt checkpoint. Log và cấu hình thực tế nằm trong `outputs/detr_dc5_b16_30k_adamw_lr2e4.0MDMAi/`.
- Thêm DETR ResNet-50 tự viết, Hungarian matching bằng SciPy, loss chính và loss phụ ở các tầng decoder. Registry `detr` chọn model local khi `variant: resnet50`.
- Kiểm tra forward của cấu hình 6 tầng encoder và 6 tầng decoder với ảnh 960×540. Chạy train, resume, COCO evaluate và infer trên ảnh/XML UA-DETRAC mẫu có cấu trúc phẳng. Kết quả bộ test CPU gồm 209 pass và 1 skip do thiếu SOICT thật.
- Chạy thử trên UA-DETRAC thật bằng RTX 3090 số 1, PyTorch 2.9.1 CUDA 12.8, batch size 4 và AMP. GradScaler bỏ qua 7 batch lúc khởi động rồi hoàn tất 10 cập nhật có loss hữu hạn. Validation COCO chạy trên 19 ảnh lấy mẫu với `val_stride=1000`. VRAM cấp phát đỉnh 1.885 MiB, PyTorch giữ đỉnh 2.430 MiB. Log local nằm trong `outputs/detr_ua_detrac_smoke.wuDGAH/`.
- Lượt baseline DETR trên RTX 3090 số 1 với batch size 4, AMP, cấu hình tối đa 20.000 bước và tắt checkpoint theo yêu cầu. Job thoát thành công sau 12.000 cập nhật vì 5 lần validation liên tiếp không cải thiện theo `min_delta=0.001`. Sáu lượt COCO validation đều dùng 1.501 ảnh. mAP cao nhất `0.0001028989` (0,0103%) ở bước 12.000. Log, cấu hình thực tế và metrics nằm trong `outputs/detr_ua_detrac_full.SxjUVb/`.
- Chẩn đoán mAP thấp trên mẫu UA-DETRAC: đưa nhãn chuẩn của 24 ảnh val qua đổi tọa độ và decode DETR rồi chấm COCO cho mAP 100%. Sau 200 cập nhật lặp trên 4 frame train, cùng weights có IoU tốt nhất trung bình 0,433 ở chế độ train (FP32) và 0,008 ở chế độ eval, khi gần như tất cả query dự đoán cùng một box. Eval AMP cho kết quả tương tự FP32. Train lại 400 cập nhật với dropout bằng 0 vẫn cho mAP 0 trên bốn ảnh. Chưa xác định nguyên nhân khiến query học vị trí kém trên toàn bộ dữ liệu. Log nằm trong `outputs/detr_ua_detrac_forward_check.h1LjBF/` và `outputs/detr_ua_detrac_dropout_check.YOFbz9/`.
- Đối chứng quá trình học với Transformer, matcher và SetCriterion chính thức của DETR trên hai frame train `MVI_20011` (1 và 161). Hai bản dùng cùng ResNet-50 ImageNet và cùng head khởi tạo ngẫu nhiên. Matching ở batch đầu khớp, tổng loss 66,239311 và 66,239288, gradient ở năm tensor đại diện có sai khác tương đối dưới 0,71%. Sau 400 cập nhật AdamW với LR cố định và AMP trên mỗi bản, cả hai chụm các query về cùng vị trí khi eval và mAP bằng 0 trên hai frame đó. Đây là đối chứng trên một batch cố định. Log ở `outputs/detr_reference_train.JQzhPL/comparison.log`.
- Đối chứng AMP và FP32 trên hai frame `MVI_20011` (1 và 161), cùng khởi tạo, AdamW với LR cố định và 400 cập nhật. AP50 đều bằng 0 và mỗi ảnh chỉ còn một vị trí góc box sau khi làm tròn theo pixel. IoU tốt nhất trung bình là 0 với AMP và 0,0048 với FP32. Lượt FP32 riêng trên frame train `MVI_20012` số 861 có một xe lớn đạt IoU 0,943, AP50 100% và mAP 90% sau 400 cập nhật. Kết quả chỉ đo trên ảnh đã train và xác nhận model học được box của một xe lớn trong phép thử này. Log ở `outputs/detr_fp32_amp_check.9HuJzV/comparison.log`.

### 2026-12-05 (FCOS — verify cuối và tách commit theo chức năng)
- Rà soát cuối toàn bộ working tree trên nhánh `feat/fcos-from-scratch`: toàn bộ 193 test CPU pass, `ruff check` trên `src`, `tests` và scripts pass, `uv pip check` và đối chiếu `requirements.txt` với `uv export` khớp chính xác, `scripts/verify_fcos_reference.py` pass cả 9 nhóm kiểm tra (`rtol=0`, `atol=0`), không còn import cũ `src.models.*` ngoài kiến trúc FCOS.
- Sửa 2 lỗi nhỏ phát hiện khi rà soát: dùng `getattr(self.train_loader, "generator", None)` trong `Trainer` (tránh `AttributeError` khi `train_loader` không phải `DataLoader`) và bỏ `--override model.min_size/max_size` đã cũ trong ví dụ FCOS ở `README.md`. Lỗi chung `benchmark_detector()` bỏ qua `include_postprocess=false` giữ nguyên ghi nhận như trong `docs/fcos_verification.md`.
- Chia toàn bộ thay đổi thành các commit nhỏ theo ý nghĩa chức năng tại local (chưa push); từng commit được tách sạch theo ranh giới module và thứ tự phụ thuộc.

### 2026-12-04 (FCOS — audit đối chiếu implementation gốc)
- Người dùng xác nhận bản gốc tại `D:\Downloads\CV from Scratch\Object Detection\Pytorch_implementation\FCOS`. Báo cáo đầy đủ: [`fcos_verification.md`](fcos_verification.md); script chạy lại: `scripts/verify_fcos_reference.py`.
- Khi đồng bộ weights/recipe, preprocessing không augment, P3–P7/raw predictions, 12 ca assignment, từng loss, postprocess/NMS và hai update qua Trainer thật của hai bản khớp chính xác (rtol=0, atol=0). Forward/loss hữu hạn ở kích thước gốc 960×540 sau padding 544×960.
- 97 test FCOS/UA-DETRAC pass; toàn bộ 193 test pass trên CPU sau thay đổi bỏ resize. Ruff và whitespace pass. CLI train hai update có COCO validation, lưu weights/checkpoint/history/plot; CLI evaluate và inference folder đã chạy bằng dữ liệu giả.
- Recipe mặc định khác bản gốc: augment chưa có tác dụng trong YAML mới, không random resize, center radius 1.5 thay 0, LR/scheduler/batch/ngân sách và tùy chọn pretraining khác. Checkpoint gốc không trực tiếp resume được wrapper mới; xem báo cáo. Không tự đổi recipe trong lượt audit.
- Phát hiện lỗi benchmark chung: `include_postprocess=false` vẫn gọi postprocess; đã kiểm tra bằng bộ đếm, chưa sửa. CUDA/dataset thật/hội tụ chưa kiểm chứng; artifact local ở `outputs/fcos_verification/`.

### 2026-12-04 (FCOS — inference ảnh, training monitor và dependency)
- Theo yêu cầu hoàn thiện cùng lượt, nối đầy đủ optimizer/scheduler, checkpoint/resume, monitor, logging và evaluate vào trainer chung; không thêm trainer FCOS riêng.
- Checkpoint bổ sung RNG Python/NumPy/PyTorch/CUDA và generator DataLoader; tương thích checkpoint cũ. Test augmentation ngẫu nhiên và dropout với num_workers=0 cho tham số cuối khớp chạy liên tục. Worker RNG/prefetch chưa được lưu để tái lập từng bit khi nhiều worker.
- Monitor ghi history JSONL, tự xuất biểu đồ loss/LR/mAP khi kết thúc, lưu đầy đủ validation gần nhất và log cấu hình optimizer/scheduler/device cùng kết quả ra console/file. Biểu đồ dùng Agg để chạy không cần GUI.
- Evaluate tự lưu JSON và báo cáo text; sửa COCO AP với max_detections khác 100 và metric kích thước khi có dự đoán ngoài nhóm. Dùng COCOeval chính thức cho backend coco.
- Inference ảnh/folder frame đọc từng batch, giữ thứ tự và tọa độ ảnh gốc; nạp plain weights hoặc checkpoint không tải ImageNet. Chưa thêm đọc trực tiếp file video.
- Cập nhật uv.lock và xuất requirements.txt từ nhóm train; giữ pyproject.toml là nguồn dependency. Đã đồng bộ .venv bằng uv sync --locked --group train --group dev; xem README và docs/fcos_usage.md.
- Kiểm tra CPU: toàn bộ 193 test pass cả trên môi trường ban đầu (PyTorch 2.9.1) và .venv theo lock mới (PyTorch 2.15.0); Ruff, uv pip check và đối chiếu requirements với uv export pass. Chưa chạy dữ liệu thật/CUDA hoặc đánh giá hội tụ.
- Chưa commit/push phần tích hợp mới.

### 2026-12-04 (FCOS — bỏ resize khỏi detector)
- Bỏ `Resize(min_size, max_size)` khỏi FCOS vì ảnh UA-DETRAC gốc 960×540 đã khớp cấu hình 540/960 nên bước này không đổi ảnh train; inference giữ nguyên kích thước ảnh đầu vào.
- `FCOSDetector` vẫn dùng chung `_prepare_images()` cho `compute_loss()` và `predict()`: mỗi đường đều đưa ảnh RGB `[0,1]` vào detector, rồi Normalize và padding theo batch. `min_size/max_size` được bỏ khỏi YAML FCOS.
- Cập nhật `docs/fcos_usage.md`; các test cấu hình FCOS không còn đặt min/max resize. Chưa chạy test trong lượt này.

### 2026-12-04 (FCOS — refactor theo chức năng, chờ review)
- Người dùng duyệt chuyển assignment/loss sang `training/fcos`, decode/postprocess sang `inference/fcos`, detector/base/registry sang `detectors`, geometry/IoU/NMS sang `ops`; `models/fcos` chỉ còn kiến trúc.
- Di chuyển cả adapter dummy/Faster R-CNN/DETR/YOLO và Torchvision base sang `detectors` để cùng vai trò; giữ logic, chỉ cập nhật import. CLI, trainer, evaluator, predictor và test dùng namespace mới.
- `Resize` nằm trong `data/transform.py` cho các pipeline cần đổi kích thước. Tại thời điểm tích hợp ban đầu, FCOS gọi Compose Resize/Normalize rồi `batch_images`; quyết định hiện tại bỏ Resize khỏi FCOS được ghi trong nhật ký mới nhất.
- Đối chiếu tensor trước/sau: loss và box/score/label khớp chính xác; state_dict trước refactor nạp được với strict=True. Kiểm tra import trong tiến trình mới để phát hiện circular imports.
- Kiểm tra sau refactor: toàn bộ 155 test pass, Ruff và whitespace pass; CLI FCOS chạy hai bước train có validation trên dữ liệu giả. Logic của bảy module detector/base/registry cũ giữ nguyên ngoài đường import.
- Chưa commit/push phần refactor; dataset thật/CUDA AMP vẫn do người dùng kiểm chứng trên Kaggle/server.

### 2026-12-04 (FCOS — tích hợp train và predict, chờ review)
- Đã push `74c28ad` lên `origin/feat/fcos-from-scratch` theo yêu cầu. Phần tích hợp mới giữ ở working tree, chưa commit/push.
- Tái sử dụng loss, geometry và postprocess/NMS của FCOS standalone. Target assignment nhận trực tiếp XYXY/nhãn 0-based, bỏ phụ thuộc VOC/config global và difficult objects; giữ regression ranges, center sampling và chọn box nhỏ nhất.
- `FCOSDetector` gọi chính `FCOS` tự viết, resize ảnh/box, Normalize dùng chung và `batch_images`. `compute_loss` trả ba loss cho Trainer hiện có; không thêm trainer riêng hay nhánh FCOS đặc biệt trong trainer chung.
- Decode l/t/r/b, score kết hợp class/centerness, bỏ padding, clip/top-k, NMS riêng từng lớp và trả tọa độ ảnh gốc. `predict` giữ nguyên mode trước đó của từng submodule.
- YAML không nạp pretrained detector/backbone theo mặc định, train toàn bộ backbone. Backbone ImageNet là tùy chọn; freeze stage giữ BatchNorm cố định. Thêm tham số focal loss/prior/min box size và `docs/fcos_usage.md`.
- Kiểm tra local: test riêng assignment/loss/postprocess và test tích hợp thật qua Trainer, checkpoint/resume cả momentum/scheduler, JPEG/XML UA-DETRAC mẫu và CLI train hai bước có validation. Chưa chạy dataset thật/GPU, CUDA AMP hay đánh giá hội tụ.
- Kết quả cuối: toàn bộ 146 test pass trên CPU; `ruff check src tests` và `git diff --check` pass. CLI dùng ảnh giả 64×96, không tải dataset hoặc weights; con số này chỉ xác nhận luồng chạy, không phải kết quả mô hình trên dữ liệu thật.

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
