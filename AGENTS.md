# VehicleDetection — Project context và hướng dẫn cho coding agent

Tài liệu này là điểm bắt đầu cho agent làm việc trong repository. Đọc trước khi
đề xuất kiến trúc hoặc sửa code. Phân biệt mục tiêu đã có trong proposal với các
lựa chọn kỹ thuật còn đang cân nhắc; không coi gợi ý là quyết định đã được duyệt.

**Phạm vi gốc là proposal người dùng cung cấp ở mục 2.** Yêu cầu viết paper,
khảo sát như survey và xây dựng experiments/ablation chi tiết quy định chiều sâu
nghiên cứu và cách thực hiện trong phạm vi đó.

## 1. Tổng quan

- **Tên đề tài:** Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control.
- **Repository:** https://github.com/vietanhnguyen2/VehicleDetection
- **Bối cảnh:** Project nghiên cứu và xây dựng hệ thống phân tích giao thông từ video,
  hướng tới ứng dụng điều khiển đèn giao thông thích ứng.
- **Trọng tâm đã xác nhận:** Tập trung xây dựng **experiments chi tiết**, gồm thiết kế
  thí nghiệm, triển khai code chạy thí nghiệm, so sánh có đối chứng và phân tích kết quả.
  Ưu tiên tổ chức code và tài liệu để từng thí nghiệm có thể chạy lại và kiểm chứng.
- **Định hướng đã xác nhận:** Xem đây là **project nghiên cứu hướng tới viết paper**,
  với tư duy khảo sát có hệ thống như một bài survey: tổ chức tri thức theo taxonomy,
  phân tích các phương pháp và khoảng trống nghiên cứu, rồi xây dựng bằng chứng thực nghiệm.
  Thiết kế experiments và ablation phải đủ chi tiết để phục vụ lập luận trong paper,
  bám sát so sánh bốn kiến trúc và cải tiến phát hiện xe nhỏ/che khuất theo proposal.
- **Ngôn ngữ trao đổi với người dùng:** Tiếng Việt, giải thích rõ và thực tế.
- **Ngôn ngữ code:** Ưu tiên tiếng Anh cho tên biến, hàm, class và cấu hình.

## 2. Mục tiêu theo proposal

### Nội dung gốc người dùng cung cấp

> This project aims to develop a smart traffic light system using deep learning-based object detection.
> We will train and evaluate different detection architectures, including Faster R-CNN, DETR, FCOS,
> and YOLO, to compare their accuracy, inference speed, and computational efficiency.
>
> Based on the experimental results, we will explore and come up with new methods to improve
> detection performance, particularly for small and occluded vehicles.

### Mục tiêu phải bám sát

1. Phát triển hệ thống đèn giao thông thông minh sử dụng object detection dựa trên deep learning.
2. Huấn luyện và đánh giá các kiến trúc **Faster R-CNN, DETR, FCOS và YOLO**.
3. So sánh độ chính xác, tốc độ suy luận và hiệu quả sử dụng tài nguyên tính toán.
4. Dựa trên kết quả thực nghiệm, nghiên cứu và đề xuất phương pháp cải thiện khả năng
   phát hiện, đặc biệt đối với **xe nhỏ và xe bị che khuất**.

**Đếm xe** và **điều khiển đèn thích ứng** thuộc bài toán ứng dụng của đề tài.
Chi tiết triển khai, tiêu chí nghiệm thu và mức độ tích hợp chưa được chốt;
điều chưa chốt là cách thể hiện và đánh giá hai phần này, không phải tự loại bỏ
chúng khỏi định hướng hệ thống.

Không tự chuyển mục tiêu thành chỉ làm demo YOLO; demo ban đầu là bước xây dựng
baseline để phục vụ các mục tiêu nghiên cứu phía trên.
Detection experiments, benchmark giữa các kiến trúc và thí nghiệm cải tiến cho xe
nhỏ/che khuất là trọng tâm nghiên cứu. Thiết kế tracking/counting và điều khiển đèn
phải liên kết với kết quả detection, theo hình thức tích hợp sẽ được xác định.

### Liên kết proposal với bằng chứng cần xây dựng

| Yêu cầu của đề tài | Công việc nghiên cứu tương ứng | Bằng chứng/đầu ra cần có |
| --- | --- | --- |
| Train và đánh giá Faster R-CNN, DETR, FCOS, YOLO | Chọn phiên bản cụ thể cho đủ bốn kiến trúc, xây cấu hình train/evaluate và protocol so sánh | Config, logs, checkpoints/tham chiếu và kết quả test của từng mô hình |
| So sánh accuracy, inference speed, computational efficiency | Benchmark chất lượng, latency/FPS và tài nguyên trên thiết lập được công bố | Bảng so sánh, đồ thị đánh đổi, mô tả phần cứng và cách đo |
| Dựa trên kết quả để đề xuất phương pháp cải tiến | Phân tích lỗi baseline kết hợp literature, hình thành giả thuyết và triển khai phương pháp ứng viên | Mô tả phương pháp, đối chứng mạnh và kết quả kiểm chứng giả thuyết |
| Tập trung xe nhỏ và xe bị che khuất | Định nghĩa nhóm đánh giá, thiết kế experiments và ablation trực tiếp cho hai vấn đề | Metrics theo nhóm, số mẫu, ablation, sensitivity và phân tích lỗi |
| Phục vụ đếm xe và điều khiển đèn thích ứng | Xác định đầu ra detection được dùng thế nào trong pipeline và kiểm chứng tác động ứng dụng theo mức tích hợp đã chốt | Thiết kế tích hợp và đánh giá counting/control tương ứng; công bố rõ phần chưa thực hiện |

Agent cần duy trì các liên kết trên khi lập kế hoạch, code và viết paper. Khảo sát
literature hỗ trợ lựa chọn và giải thích thí nghiệm; một bảng benchmark đơn thuần
chưa hoàn thành mục tiêu đề xuất phương pháp cải tiến trong proposal. Nếu cần giảm
phạm vi vì tài nguyên, nêu rõ phần thiếu để người dùng quyết định thay vì tự bỏ mục tiêu.

### Cách tư duy khi làm nghiên cứu

- Mọi lựa chọn kỹ thuật cần gắn với câu hỏi nghiên cứu, bằng chứng từ literature
  hoặc kết quả phân tích lỗi; ghi rõ cơ sở lựa chọn.
- Xây dựng mạch lập luận **literature -> research gap -> research question ->
  hypothesis -> experiment -> evidence -> claim -> limitation**.
- Related work cần tổng hợp và phản biện: các phương pháp khác nhau ở giả định,
  cơ chế, dữ liệu, cách đánh giá và giới hạn nào; tránh chỉ liệt kê tên paper.
- Tư duy như survey là yêu cầu về chiều sâu khảo sát. Hướng thực hiện vẫn là nghiên
  cứu thực nghiệm và đề xuất cải tiến theo proposal; loại bài và venue cụ thể chưa chốt.
- Benchmark có kiểm soát và phân tích lỗi làm cơ sở cho đề xuất phương pháp cải tiến.
  Đánh giá tính mới và đóng góp thực tế sau khảo sát, experiments và ablation;
  chưa được coi một ý tưởng là contribution đã chứng minh.
- Không khẳng định novelty, SOTA, quan hệ nhân quả hoặc khả năng xuất bản khi chưa
  có khảo sát và bằng chứng phù hợp. Kết quả không cải thiện cũng cần được phân tích.

## 3. Trạng thái hiện tại

Cập nhật lần cuối: 2026-12-13. **Tiến độ chi tiết, việc đang làm và bước tiếp theo
nằm trong [`docs/HANDOFF.md`](docs/HANDOFF.md) — đọc file đó ngay sau file này.**

- Môi trường làm việc: server lab2 (`192.168.100.141`, Linux, dùng chung, 3× RTX 3090),
  truy cập qua VS Code Remote SSH. Repo ở `~/projects/VehicleDetection`.
- Dataset chính đã chọn: **UA-DETRAC** (bản chính thức), đã tải đủ vào `data/raw/UA-DETRAC/`.
  Ngày 2026-12-07 người dùng chốt hoàn tất luồng và thí nghiệm trên **UA-DETRAC trước**,
  sau đó mới chuyển sang dataset khác. Xem `docs/HANDOFF.md` để biết các quyết định trước đó.
- Đã hoàn tất audit/EDA, chốt quy tắc dữ liệu v1 (D1–D8) và `configs/ua_detrac_split.json`.
- Đã xây khung code đa mô hình trong `src/` (`config`, `data` contracts + `dummy` loader,
  `models` chứa kiến trúc, `detectors` chứa registry & detector cho `faster_rcnn`, `fcos`, `detr`, `yolo`, `training` engine,
  `evaluation` hỗ trợ D4/D5/D6 & speed benchmarker, `inference`, `cli`) cùng `CONTRIBUTING.md`,
  `configs/experiments/*.yaml`, `docs/architecture_and_plan.md` và bộ test `tests/`.
- Trên nhánh `feat/ua-detrac-dataloader`, phần 1–2 đã thêm package `src/data/ua_detrac/`
  (tách `dataset.py`, `dataloader.py`, `utils.py` để dễ review):
  `UADetracDataset` nhận đường dẫn folder tổng và đọc đúng cấu trúc lồng trong `DATASET_STRUCTURE_VI.md`,
  trả mẫu theo contracts và giữ metadata gốc. `build_ua_detrac_loaders` đã được đăng ký với tên `ua_detrac`.
  Train/val tách trọn nhóm cảnh theo `configs/ua_detrac_split.json`; stride lấy từ config thí nghiệm.
  Train áp dụng D7 khi bật `data.mask_ignored_on_train` (tô xám 0.5, bỏ GT ≥ 50% trong hợp vùng ignore);
  val/test giữ nguyên ảnh và GT để evaluator áp dụng D6.
  Phần 3 đã có `scripts/preview_ua_detrac.py` để vẽ box/ignore và xem masking train;
  hướng dẫn cấu hình, chạy server và notebook Kaggle ở `docs/ua_detrac_usage.md`.
  Theo yêu cầu người dùng, agent kiểm tra bằng dữ liệu mẫu ở local; người dùng tự chạy dataset thật trên Kaggle/server.
  Người dùng đã duyệt toàn bộ phần data UA-DETRAC và yêu cầu chia commit theo chức năng (2026-12-03).
- Transform dùng chung nằm trong **một file `src/data/transform.py`**, theo yêu cầu người dùng:
  `Compose`, `ToTensor`, `Resize`, `Normalize`, `RandomHorizontalFlip`, `ColorJitter`, `GaussianBlur`, `RandomGrayscale`.
  Dataset/inference dùng chung `ToTensor`; augment chỉ bật cho train qua config và mặc định tắt.
  Dataset trả RGB `[0, 1]`; DETR/Torchvision gọi Normalize dùng chung ở đầu vào model để tránh normalize hai lần.
  Masking ignore chạy sau augment màu để giữ xám 0.5; raw XML metadata giữ nguyên.
  `data.augment_enabled` tắt/bật toàn bộ augment; từng phương pháp có xác suất riêng (`0` là tắt).
  Theo yêu cầu người dùng, không thêm random resize, Gaussian noise hoặc crop.
- Chưa hoàn tất benchmark đa mô hình trên dữ liệu thật/GPU lab2, chưa chốt deadline và mức tích hợp đếm xe/điều khiển đèn.
- **Quyết định mô hình (2026-12-03):** tự triển khai từ đầu cả Faster R-CNN, FCOS, DETR và YOLO;
  không dùng các detector dựng sẵn từ Torchvision, Hugging Face hoặc Ultralytics làm triển khai cuối.
  Các adapter thư viện trong nhánh hiện tại là khung tích hợp ban đầu, sẽ được thay bằng model tự viết.
- **FCOS (2026-12-03):** data/transform đã merge vào `dev` qua PR #2. Nhánh
  `feat/fcos-from-scratch` bắt đầu từ `dev` mới nhất; người dùng duyệt làm kiến trúc trước.
  `src/models/fcos/` đã có ResNet50, FPN, head và FCOS tái sử dụng từ code standalone của người dùng,
  nhận `num_classes` rõ ràng, không phụ thuộc config VOC. Forward nhận tensor đã normalize/pad,
  trả raw predictions và P3–P7. Theo review của người dùng, đã bỏ adapter FCOS Torchvision.
  Ngày 2026-12-04 đã nối target assignment, loss và decode/NMS qua `FCOSDetector`
  trong `src/detectors/local/fcos.py`; registry `fcos` dùng model tự viết, trainer/evaluator chung.
  Theo refactor đã duyệt, `models/fcos` chỉ chứa kiến trúc; loss/assignment ở
  `training/fcos`, decode/postprocess ở `inference/fcos`, IoU/NMS/point geometry ở `ops`.
  Base, registry và các adapter còn lại ở `detectors`; factory import từ `src.detectors`.
  FCOS dùng chung `ResNetFPNDetector` với RetinaNet: resize giữ tỉ lệ theo `min_size`/`max_size`
  (không đổi kích thước khi ảnh khớp preset 540×960 trên UA-DETRAC hoặc 720×1280 trên SOICT) và
  chuẩn hóa bằng `data/transform.py`, rồi padding theo batch qua `data/collate.py`.
  YAML mặc định không nạp pretrained detector/backbone, train toàn bộ backbone;
  ImageNet V1 cho backbone là tùy chọn. Hướng dẫn chạy ở `docs/fcos_usage.md`.
- **Faster R-CNN (2026-12-16, nhánh `refactor/faster-rcnn-convention`):** code tự viết của người phụ trách
  được chuyển vào codebase theo cùng convention: kiến trúc (FPN P2–P6, RPN head, RoI head) ở
  `src/models/faster_rcnn/`, matching/sampling/loss ở `src/training/faster_rcnn/`, proposal và
  postprocess ở `src/inference/faster_rcnn/`, anchor/box coder dùng chung `ops/anchors.py`,
  detector `src/detectors/local/faster_rcnn.py` kế thừa `ResNetFPNDetector`. Biến thể
  `resnet50_fpn_local` (BatchNorm, ImageNet V1 tùy chọn) và `resnet50_fpn_gn_scratch` (GroupNorm,
  train từ đầu); biến thể khác vẫn dùng adapter Torchvision tham chiếu. Config UA-DETRAC/SOICT và
  notebook Kaggle (`--model faster_rcnn`). Đã kiểm tra hành vi khớp bản gốc trên CPU. Xem `docs/faster_rcnn_usage.md`.
- **DETR (2026-12-07):** biến thể `resnet50` trong `configs/experiments/detr_r50.yaml`
  dùng DETR gốc tự viết với trainer và evaluator chung, theo cùng convention với FCOS/RetinaNet
  (refactor 2026-12-16): kiến trúc ở `src/models/detr/`, Hungarian matcher và loss ở
  `src/training/detr/`, decode ở `src/inference/detr/`, đổi box/GIoU ở `src/ops/boxes.py`,
  đóng băng backbone qua `detectors/local/resnet.py` dùng chung; adapter Hugging Face tách
  sang `detectors/reference/detr_hf.py` làm tham chiếu. Có config SOICT và notebook Kaggle
  (`--model detr`). Xem `docs/detr_usage.md`.
  Đã kiểm tra train, resume, evaluate và infer trên fixture UA-DETRAC bằng CPU.
  Loader UA-DETRAC nhận cấu trúc phẳng trên lab2 và cấu trúc lồng trên Kaggle.
  Lượt baseline trên UA-DETRAC thật dừng sớm ở bước 12.000 với mAP validation cao nhất 0,0103%. Xem `docs/HANDOFF.md`.
- **RetinaNet (2026-12-07, nhánh `feat/retinanet-from-scratch`):** một thành viên phụ trách train RetinaNet
  tự viết; là **baseline bổ sung** ngoài bốn kiến trúc của proposal (người dùng xác nhận 2026-12-07).
  ResNet50/FPN chuyển sang `src/models/backbones/` dùng chung với FCOS (state_dict FCOS không đổi);
  head ở `models/retinanet`, anchor/box coder ở `ops/anchors.py`, matcher/loss ở `training/retinanet`,
  postprocess ở `inference/retinanet`, detector `retinanet` kế thừa `detectors/local/resnet.py` cùng FCOS.
  Thiết kế theo paper (9 anchor, IoU 0.5/0.4, focal loss, smooth L1 β=1/9, NMS 0.5); recipe train giữ y FCOS
  để so sánh anchor-based và anchor-free có kiểm soát. Notebook Kaggle sinh bằng
  `scripts/build_kaggle_notebook.py --model fcos|retinanet|detr|faster_rcnn|all`. Xem `docs/retinanet_usage.md`.
- **Benchmark mô hình đã train (2026-12-13):** `src.cli.compare` + notebook `notebooks/benchmark_models_kaggle.ipynb`
  (build bằng `scripts/build_kaggle_benchmark_notebook.py`) đo mAP@0.5/mAP, tham số, GFLOPs, latency mỗi ảnh
  (mean/p50/p95/p99, FPS) và peak VRAM cho mọi run có `resolved_config.json` + `checkpoints/best_weights.pth`,
  batch size 1, mỗi lần một mô hình. Xem `docs/benchmark_usage.md`. Lượt Kaggle T4 ×2 ngày 2026-12-14 đã đo đủ 8 run
  (kết quả ở `result/benchmark_kaggle_2026-12-14/`, không commit).
  Ngày 2026-12-16 (nhánh `feat/benchmark-all-models`): benchmark chạy song song nhiều GPU (`--devices`, mỗi GPU một
  model một lúc), `--cudnn-benchmark`, `--run-name`; input đủ 8 run (Faster R-CNN, FCOS, RetinaNet, YOLO26m × UA-DETRAC/SOICT,
  Kaggle dataset `models`). Cả 8 weight nạp strict vào code hiện tại.

- **YOLO26m (2026-12-13)** dùng detector PyTorch tự viết với MuSGD, ProgLoss và suy luận
  one-to-one. Preset mặc định fine-tune backbone từ YOLO26m COCO, giữ nguyên cách khởi tạo
  neck và head. Xem [hướng dẫn](docs/yolo_usage.md) và [preset](configs/experiments/yolo26m.yaml).
  Đã kiểm tra trên CPU với dữ liệu mẫu. Chưa xác minh cấu hình mới trên UA-DETRAC thật.

Cập nhật phần này khi các quyết định hoặc mốc triển khai thực sự thay đổi.
Không ghi một tính năng là đã có khi mới chỉ được đề xuất.

## 4. Hướng triển khai đã thảo luận, chưa phải quyết định cuối cùng

Pipeline dự kiến:

```text
Video / camera
    -> Phát hiện phương tiện
    -> Theo dõi ID xe qua các frame
    -> Đếm theo hướng và/hoặc ước lượng hàng chờ
    -> Tạo đầu vào cho bộ điều khiển đèn
    -> Mô phỏng và đánh giá
```

- Các đề xuất dùng detector dựng sẵn dưới đây đã được thay bằng quyết định tự triển khai cả bốn model (2026-12-03).
- YOLO là ứng viên baseline ban đầu; ByteTrack là ứng viên cho tracking.
- Sau khi baseline hoạt động, mở rộng benchmark sang các kiến trúc trong proposal.
- Tự triển khai model từ đầu; không coi việc tắt pretrained weights trên detector dựng sẵn là đáp ứng yêu cầu này.
- Python, PyTorch và OpenCV là các công cụ nền tảng đang được cân nhắc; Ultralytics không phải triển khai model cuối.
- SUMO cùng TraCI là một phương án mô phỏng điều khiển đèn; chưa được lựa chọn chính thức.
- UA-DETRAC đã được chọn làm dataset chính (2026-11-22); xem `docs/HANDOFF.md`.

Không tự cài toàn bộ stack hoặc xây toàn bộ pipeline khi yêu cầu hiện tại chỉ liên
quan đến một phần nhỏ. Kiểm tra repo và yêu cầu mới nhất trước khi triển khai.

## 5. Những quyết định còn mở

| Chủ đề | Cần xác định |
| --- | --- |
| Phạm vi nghiệm thu | Mức độ tích hợp/demo, tiêu chí nghiệm thu và deliverables cho các mục tiêu đã có trong proposal |
| Bối cảnh giao thông | Việt Nam hay bối cảnh khác; giao lộ nào; góc camera cố định hay di động |
| Lớp phương tiện | Danh sách lớp và quy tắc nhãn; có xe máy hay không |
| Dữ liệu | **Hoàn tất UA-DETRAC trước** (2026-12-07), theo **quy tắc dữ liệu v1 (D1–D8)** trong `docs/dataset.md` và `configs/ua_detrac_split.json`. Còn mở: stride train chính thức (5 hay 10) theo ngân sách GPU, độ phân giải đầu vào |
| Mô hình | Phiên bản, backbone, kích thước và pretrained checkpoint cho mỗi kiến trúc |
| Phần cứng | Máy train: lab2 (3× RTX 3090 dùng chung, chỉ dùng card trống). Còn mở: máy chạy demo, ngân sách GPU-giờ |
| Real-time | FPS/latency mục tiêu, độ phân giải đầu vào và số luồng video |
| Đếm xe | Đếm qua vạch, theo hướng, số xe trong vùng hoặc số xe đang chờ |
| Điều khiển đèn | Môi trường mô phỏng, đầu vào, logic chọn pha và tiêu chí so sánh |
| Nghiên cứu | Yêu cầu về tính mới, hướng cải tiến và ngân sách thí nghiệm |
| Paper | Loại bài, research questions cuối cùng, phạm vi literature, contribution và venue mục tiêu |
| Tổ chức | Deadline, số thành viên và các deliverable được yêu cầu |

Nếu công việc phụ thuộc trực tiếp vào một quyết định còn mở, nêu rõ giả định hoặc
hỏi người dùng. Tiếp tục các phần độc lập có thể làm được; không hỏi lại điều đã
được xác nhận trong hội thoại hoặc trong tài liệu mới hơn của repo.

## 6. Khảo sát literature theo tư duy survey

Trước khi chốt hướng cải tiến, lập bản đồ nghiên cứu và xác định các khoảng trống
có thể kiểm chứng trong phạm vi dữ liệu, thời gian và tài nguyên của nhóm.
Ưu tiên literature phục vụ bốn kiến trúc trong proposal, bài toán real-time,
xe nhỏ/che khuất và mối liên hệ với đếm xe/điều khiển đèn. Mọi mở rộng khảo sát cần
giải thích đóng góp cho các mục tiêu này.

- Ghi chiến lược tìm kiếm: nguồn tra cứu, từ khóa, khoảng thời gian, ngày tìm và
  tiêu chí đưa vào/loại ra. Phân biệt khảo sát có cấu trúc với systematic review;
  chỉ gọi là systematic review nếu thực hiện và ghi lại protocol tương ứng.
- Ưu tiên paper gốc và code/tài liệu chính thức để xác minh phương pháp, kết quả.
  Đọc nội dung liên quan trước khi ghi một nhận định; không tạo citation hoặc DOI giả.
- Xây taxonomy theo các trục có ý nghĩa cho bài toán: họ detector, xử lý đa tỉ lệ,
  xe nhỏ, che khuất, thông tin thời gian, tracking/counting và hiệu quả tính toán.
  Điều chỉnh taxonomy theo tài liệu thực sự tìm được.
- Với từng công trình, ghi: citation/link, năm/phiên bản, vấn đề, cơ chế chính,
  backbone/pretraining, dataset/split, metric, phần cứng, thiết lập đo tốc độ,
  kết quả liên quan, hạn chế, code/weights và mức độ có thể tái lập.
- Tạo bảng so sánh và tổng hợp theo nhóm phương pháp: điểm thống nhất, kết quả
  mâu thuẫn, điều kiện khiến phương pháp hiệu quả và câu hỏi còn bỏ ngỏ.
- Tách **số liệu được báo cáo trong paper gốc** khỏi **số liệu nhóm tự tái lập**.
  Không xếp hạng trực tiếp các số liệu khác dataset, split, đầu vào hoặc phần cứng
  như thể chúng đến từ cùng một benchmark.
- Mỗi research gap cần trỏ về nguồn và nêu điều chưa được giải quyết/kiểm chứng,
  vì sao quan trọng, cách kiểm tra và giới hạn phạm vi của nhận định.
  Chưa tìm thấy nghiên cứu trong các nguồn đã đọc không đồng nghĩa chưa ai từng làm.

## 7. Yêu cầu xây dựng experiments chi tiết

### Research questions và bản đồ bằng chứng

Các câu hỏi dưới đây là điểm khởi đầu để tinh chỉnh sau khảo sát, chưa phải giả
thuyết đã được chứng minh hoặc danh sách experiments đã duyệt:

| ID | Câu hỏi nghiên cứu dự kiến | Bằng chứng cần thiết |
| --- | --- | --- |
| RQ1 | Faster R-CNN, DETR, FCOS và YOLO đánh đổi accuracy, latency và tài nguyên thế nào với các cấu hình được chọn trong bối cảnh giao thông mục tiêu? | Benchmark đủ bốn kiến trúc, kết quả nhiều lần chạy, đồ thị accuracy–latency và tài nguyên |
| RQ2 | Kích thước, che khuất và điều kiện cảnh ảnh hưởng đến lỗi phát hiện thế nào? | Kết quả theo nhóm có định nghĩa rõ, số mẫu, phân tích lỗi và ví dụ định tính |
| RQ3 | Cải tiến được đề xuất có hiệu quả không, và từng thành phần đóng góp thế nào? | Baseline mạnh, đối chứng phù hợp, ablation thành phần/tổ hợp và chi phí phát sinh |
| RQ4 | Kết luận có ổn định khi đổi seed, hyperparameter hoặc camera/cảnh không? | Lặp seed, sensitivity analysis và đánh giá ngoài miền nếu dữ liệu/ngân sách cho phép |
| RQ5 | Kết quả detection và cải tiến cho xe nhỏ/che khuất ảnh hưởng thế nào đến đếm xe và đầu vào điều khiển đèn? | Thiết kế đánh giá downstream theo mức tích hợp được chốt, sai số đếm/ước lượng và kết quả điều khiển nếu đã tích hợp |

RQ1–RQ3 trực tiếp phục vụ nội dung nghiên cứu trong proposal; RQ4 kiểm tra độ tin cậy
của kết luận, RQ5 nối với bài toán hệ thống. Chi tiết thực thi RQ5 cần được chốt theo
mức tích hợp. Không suy ra đếm xe hoặc điều khiển tốt hơn chỉ từ mAP tăng.

Mỗi claim dự kiến trong paper phải liên kết được tới RQ, experiment ID, run ID và
bảng/hình hỗ trợ. Giới hạn claim theo đúng cấu hình, dữ liệu và điều kiện đã kiểm tra;
không khái quát ưu thế của cả một họ mô hình từ một phiên bản duy nhất.

### Đặc tả bắt buộc cho từng experiment

Khi lập kế hoạch hoặc code cho nghiên cứu, agent cần cụ thể hóa từng experiment
thành một cấu hình và quy trình có thể thực thi. Với mỗi thí nghiệm, xác định:

1. **ID và mục tiêu:** Câu hỏi nghiên cứu hoặc giả thuyết cần kiểm tra.
2. **Baseline và đối chứng:** So sánh với cấu hình nào, vì sao chọn cấu hình đó.
3. **Dữ liệu:** Phiên bản dataset, lớp xe, tập train/validation/test, tiền xử lý và
   các nhóm đánh giá như xe nhỏ hoặc mức độ che khuất.
4. **Biến thí nghiệm:** Yếu tố thay đổi, yếu tố giữ cố định; với ablation, tách từng
   thành phần trước khi đánh giá cấu hình kết hợp.
5. **Cấu hình train:** Kiến trúc/backbone, checkpoint khởi tạo, độ phân giải, batch
   size, optimizer, learning rate/scheduler, augmentation, số epoch và seed.
6. **Quy trình đánh giá:** Metric chính/phụ, cách chọn checkpoint trên validation,
   ngưỡng xử lý đầu ra và cách đo tốc độ/tài nguyên. Không dùng test để chọn cấu hình.
7. **Tài nguyên và lần chạy:** Thiết bị, thời gian dự kiến, số seed/lần lặp phù hợp
   ngân sách. Khi có nhiều lần chạy, báo trung bình và độ phân tán; nếu chỉ chạy
   một lần, ghi rõ giới hạn đó.
8. **Cách thực thi:** File config, lệnh train/evaluate/benchmark và dependencies
   cần thiết. Ghi rõ phần chưa chạy hoặc đang chờ dữ liệu/phần cứng.
9. **Đầu ra:** Config thực tế, log, checkpoint hoặc tham chiếu checkpoint, metrics
   dạng máy đọc được, bảng/biểu đồ và ví dụ dự đoán đúng/sai phục vụ phân tích.
10. **Tiêu chí kết luận:** Kết quả nào hỗ trợ hoặc không hỗ trợ giả thuyết; phân tích
    đánh đổi độ chính xác, tốc độ và tài nguyên, thay vì chỉ chọn số mAP cao nhất.

Các nhóm experiments dự kiến dưới đây là khung để chi tiết hóa sau khi chọn dữ liệu
và phần cứng, chưa phải danh sách cấu hình đã chốt hoặc kết quả đã có:

| Nhóm | Nội dung cần thiết kế |
| --- | --- |
| Baseline | Fine-tune và đánh giá Faster R-CNN, DETR, FCOS, YOLO theo protocol chung |
| Phân tích lỗi | Đánh giá theo lớp xe, kích thước và mức độ che khuất khi dữ liệu hỗ trợ |
| Cải tiến và ablation | Kiểm tra từng thay đổi được chọn từ phân tích lỗi, rồi kiểm tra tổ hợp |
| Tốc độ và tài nguyên | Đo latency/FPS, bộ nhớ và đánh đổi chất lượng trên phần cứng xác định |
| Độ ổn định/tổng quát | Lặp seed hoặc đánh giá cảnh/camera khác nếu dữ liệu và ngân sách cho phép |
| Ứng dụng hệ thống | Đo ảnh hưởng của detector đến counting/đầu vào control và đánh giá tích hợp theo hình thức được chốt |

Khi bắt đầu triển khai experiments, lưu kế hoạch chi tiết trong tài liệu riêng
(ví dụ `docs/experiments.md`) và liên kết với các config/script tương ứng. Giữ
`AGENTS.md` làm context chung; cập nhật quyết định đã chốt và đường dẫn đến kế hoạch.
Không tự bịa giá trị hyperparameter đã được duyệt, thời gian chạy hoặc số liệu.

### Protocol so sánh và kiểm soát yếu tố gây nhiễu

- Phân biệt benchmark kiến trúc với so sánh hệ thống thực tế. Khác backbone,
  pretraining, số tham số, độ phân giải hoặc recipe có thể ảnh hưởng kết quả;
  công bố khác biệt và không quy toàn bộ chênh lệch cho kiến trúc detector.
- Xác định mục tiêu so sánh trước: recipe tham chiếu được điều chỉnh cho từng mô
  hình, ngân sách compute tương đương hoặc ràng buộc latency tương đương. Không ép
  mọi kiến trúc dùng cùng optimizer/số epoch rồi mặc định như vậy là công bằng.
- Ghi ngân sách tuning cho từng phương pháp; baseline cần được tune hợp lý với
  cùng quy tắc chọn trên validation. Không so phương pháp mới đã tune kỹ với baseline
  có thiết lập yếu hoặc chưa hội tụ mà không công bố giới hạn đó.
- Chốt protocol và metric chính trước lượt đánh giá test dùng cho kết luận.
  Theo dõi mọi lần sử dụng test; nếu kết quả test đã dẫn đến sửa phương pháp,
  công bố việc đó và cần holdout độc lập để kiểm chứng claim tổng quát hóa.

### Ablation study và sensitivity analysis

- Mỗi ablation cần nêu giả thuyết về cơ chế, biến được thay đổi, yếu tố giữ cố định,
  metric chịu ảnh hưởng dự kiến và kết quả nào sẽ không ủng hộ giả thuyết.
- Với hai thành phần A/B, ma trận tối thiểu để xem đóng góp và tương tác là:

| Cấu hình | A | B | Mục đích |
| --- | --- | --- | --- |
| Baseline | Tắt | Tắt | Mốc so sánh |
| Baseline + A | Bật | Tắt | Hiệu quả riêng của A |
| Baseline + B | Tắt | Bật | Hiệu quả riêng của B |
| Baseline + A + B | Bật | Bật | Hiệu quả kết hợp và tương tác |

- Với nhiều thành phần, phối hợp thêm từng phần từ baseline và bỏ từng phần khỏi
  cấu hình đầy đủ; chọn các tương tác có cơ sở nghiên cứu. Không mặc định phải chạy
  mọi tổ hợp khi ngân sách không cho phép; nêu rõ phần chưa kiểm chứng.
- Giữ split, quy tắc chọn checkpoint, ngân sách train/tuning và điều kiện đo nhất
  quán trong một so sánh đối chứng; công bố mọi thay đổi phụ thuộc bắt buộc.
- So với một đối chứng có compute/số tham số tương đương khi cần phân biệt hiệu
  quả của cơ chế mới với lợi ích chỉ đến từ tăng dung lượng hoặc độ phân giải.
- Sensitivity analysis kiểm tra các giá trị hyperparameter quan trọng được chọn
  trước trên validation. Ghi khoảng khảo sát, lý do chọn và độ ổn định, không chỉ
  báo giá trị tốt nhất. Sensitivity không thay thế ablation thành phần.
- Với so sánh chính, ưu tiên dùng cùng tập seed giữa các cấu hình và báo từng run
  cùng trung bình/độ phân tán. Số lần lặp cụ thể cần chốt theo ngân sách; không
  kết luận từ chênh lệch rất nhỏ khi chưa đánh giá biến thiên.
- Nếu dùng confidence interval hoặc kiểm định, nêu đơn vị lấy mẫu và giả định.
  Với video, cân nhắc lấy mẫu theo video/camera thay vì coi các frame liền kề là
  những quan sát độc lập. Không mặc định khác biệt có ý nghĩa thống kê.

### Đầu ra phục vụ paper

- Bảng benchmark chính có accuracy, latency, tài nguyên và cấu hình so sánh.
- Bảng ablation có từng thành phần, kết quả so với baseline và chi phí tăng thêm.
- Bảng/biểu đồ theo kích thước, che khuất hoặc điều kiện cảnh khi có nhãn phù hợp;
  ghi định nghĩa nhóm và số mẫu, không dùng nhóm quá ít mẫu để kết luận rộng.
- Đồ thị accuracy–latency và sensitivity, cùng ví dụ thành công/thất bại được chọn
  theo quy tắc công bố rõ, tránh chỉ trình bày các trường hợp thuận lợi.
- Phần discussion giải thích cơ chế khả dĩ, kiểm tra cách giải thích thay thế,
  phân biệt quan sát với suy luận và nêu threats to validity/limitations.
- Lưu liên kết từ bảng/hình tới script tổng hợp, metrics gốc và run/config; bảng
  trong paper phải được tạo từ kết quả đã lưu, không nhập số liệu phỏng đoán.

## 8. Nguyên tắc dữ liệu và đánh giá

### Detection và benchmark

- Chốt danh sách lớp, quy tắc annotation và tập test trước khi so sánh mô hình.
- Với dữ liệu video, tránh chia ngẫu nhiên các frame gần nhau vào train và test.
  Ưu tiên tách theo video/cảnh quay; nếu đánh giá khả năng tổng quát qua camera thì
  tách camera và công bố rõ cách chia.
- Dùng cùng tập test và định nghĩa metric cho các detector.
- Ghi rõ cấu hình đầu vào, pretrained weights, augmentation, ngân sách train,
  phần cứng và phiên bản thư viện. Giải thích các khác biệt cần thiết giữa kiến trúc.
- Theo dõi mAP50–95, precision và recall; bổ sung đánh giá xe nhỏ/che khuất khi có
  nhãn hoặc tiêu chí phân nhóm rõ ràng.
- Chỉ chọn hướng cải tiến sau khi có baseline và phân tích lỗi. Kiểm chứng từng
  thay đổi bằng thí nghiệm đối chứng; không mặc định thay đổi sẽ cải thiện kết quả.

### Tracking, counting và điều khiển

- Phân biệt số xe xuất hiện trong một frame với tổng số xe đi qua theo thời gian.
- Với đếm qua vạch, dùng ID và quy tắc hướng di chuyển để hạn chế đếm trùng.
- Phân biệt **lưu lượng xe qua vạch** với **hàng chờ trước đèn**. Số xe nằm trong
  một vùng chưa đủ để kết luận chúng đang dừng hoặc xếp hàng.
- Đánh giá đếm xe bằng video có số đếm tham chiếu, ghi rõ khoảng thời gian và hướng.
- Nếu triển khai điều khiển đèn, so sánh với một baseline chu kỳ cố định dưới cùng
  nhu cầu giao thông; đo thời gian chờ và chiều dài hàng chờ.
- Logic điều khiển cần thể hiện pha đèn, thời gian xanh tối thiểu/tối đa và các
  khoảng chuyển pha phù hợp với mô hình giao lộ đã chọn.
- Kết quả mô phỏng chỉ được mô tả là kết quả mô phỏng; triển khai đèn ngoài thực tế
  chưa nằm trong phạm vi đã xác nhận.

### Tốc độ và khả năng tái lập

- Phân biệt latency của detector với latency toàn pipeline, bao gồm các bước
  tiền xử lý, tracking và counting khi các bước này được bật.
- Ghi phần cứng, device, batch size, độ phân giải và cách đo. Không suy ra FPS
  trên máy người dùng từ benchmark của nhà cung cấp.
- Lưu config, seed, nguồn dữ liệu và checkpoint đủ để chạy lại thí nghiệm.
- Không tự tạo số liệu, bảng kết quả, tuyên bố real-time hoặc kết luận cải thiện
  khi chưa thực sự đo và kiểm chứng.

## 9. Cách làm việc trong repository

- **Quy trình Git:** Đọc [`CONTRIBUTING.md`](CONTRIBUTING.md) trước khi tạo branch, commit hoặc mở PR.
  Tóm tắt: không commit trực tiếp lên `main` hoặc `dev`; tạo branch từ `dev` theo dạng
  `feat/<kebab-description>` (hoặc `fix/`, `refactor/`, `docs/`), PR target `dev`,
  commit theo `<commit_type>(<scope>): <message>`.
- **Cấu trúc package:** `src` là top-level package (`tool.uv.package = false` trong `pyproject.toml`),
  import tuyệt đối dạng `from src.detectors import build_detector` và chạy CLI bằng
  `uv run python -m src.cli.<train|evaluate|benchmark|infer>`.
- **Thêm model / biến thể mới:** đặt kiến trúc trong `src/models/`, detector kế thừa
  `BaseDetectorAdapter` trong `src/detectors/local/`, gắn `@register_detector("<name>")`,
  import trong `src/detectors/__init__.py` và thêm YAML trong `configs/experiments/`.
- Ưu tiên code dễ đọc, các bước chạy rõ ràng và cấu hình có thể thay đổi.
- Ưu tiên config và script phục vụ experiments có thể tái lập; giao diện demo chỉ
  triển khai khi có yêu cầu hoặc cần thiết để kiểm tra kết quả.
- Khi cần các tài liệu nghiên cứu riêng, dùng [`docs/architecture_and_plan.md`](docs/architecture_and_plan.md)
  cùng `docs/literature_review.md`, `docs/experiments.md` và `docs/paper_outline.md` khi triển khai.
- Giữ detection, tracking, counting, evaluation và control thành các phần độc lập có thể kiểm thử riêng.
- Không hard-code đường dẫn tuyệt đối theo máy cá nhân.
- Khi thêm dependencies, ghi vào `pyproject.toml` (và cập nhật `README.md`).
- Không đưa dataset, video dung lượng lớn, weights hoặc output thí nghiệm vào Git
  theo mặc định. Khi thêm các tài nguyên này, dùng `.gitignore` và ghi cách lấy chúng.
- Chạy kiểm tra phù hợp với thay đổi (`ruff check src tests` và `pytest`). Báo rõ điều đã kiểm tra
  và giới hạn do thiếu dữ liệu, dependencies hoặc phần cứng; không báo đã train/test nếu chưa chạy.
- Khi người dùng chốt một lựa chọn kỹ thuật, cập nhật tài liệu liên quan để agent
  sau không tiếp tục coi lựa chọn đó là chưa quyết định.

## 10. Mốc triển khai gợi ý

Đây là thứ tự tham khảo, chưa phải lịch đã cam kết:

1. Chốt phạm vi, dữ liệu, lớp xe, phần cứng và tiêu chí đánh giá.
2. Khảo sát literature, lập taxonomy/bảng so sánh, xác định research gaps và RQ.
3. Xây dựng kế hoạch experiments chi tiết: giả thuyết, ma trận benchmark/ablation,
   config, protocol đánh giá, ngân sách và bản đồ claim–evidence.
4. Chạy thử một baseline để kiểm tra dữ liệu, code train/evaluate và cách đo tốc độ.
5. Thực hiện các experiments baseline và benchmark detector trong proposal.
6. Phân tích lỗi xe nhỏ/che khuất; thực hiện experiments cải tiến, ablation và sensitivity.
7. Kiểm tra độ ổn định/tổng quát theo ngân sách; tổng hợp bằng chứng và kết quả không cải thiện.
8. Thực hiện experiments tracking/counting và điều khiển đèn theo hình thức tích hợp
   đã chốt, liên kết kết quả hệ thống với các detector và phương pháp cải tiến.
9. Viết paper từ kết quả đã kiểm chứng: related work, method/protocol, results,
   discussion, limitations; hoàn thiện artifacts tái lập và demo theo yêu cầu.
