# Dữ liệu UA-DETRAC cho VehicleDetection

UA-DETRAC gồm các chuỗi ảnh giao thông từ camera cố định. Ảnh gốc là JPEG
960 × 540, quay ở 25 fps. Nhãn gồm bốn lớp `car`, `bus`, `van`, `others`;
benchmark chia 60 video train và 40 video test theo địa điểm quay.
[Nguồn dữ liệu](https://sites.google.com/view/daweidu/projects/ua-detrac) ·
[Paper benchmark](https://faculty.ucmerced.edu/mhyang/papers/cviu2020_detrac.pdf)

## Cách đọc dữ liệu

| Thành phần | Ý nghĩa |
| --- | --- |
| `DETRAC-Images/MVI_*/imgNNNNN.jpg` | Một ảnh tương ứng với một frame. Thư mục ảnh chứa cả train lẫn test. |
| `DETRAC-{Train,Test}-Annotations-XML/MVI_*.xml` | Một XML mỗi video. Dùng thư mục XML để xác định split. |
| `frame/@num` | Ghép với tên ảnh có 5 chữ số, ví dụ frame 1 là `img00001.jpg`. |
| `target/@id` | ID theo dõi trong phạm vi video. Dùng cặp `(video_id, target_id)` làm khóa. Để đo xe qua vạch còn cần vị trí vạch và quy tắc hướng. |
| `box` | Bốn số thực `left, top, width, height`, đơn vị pixel trên ảnh gốc. |
| `occlusion/region_overlap` | Vùng chồng lấp giữa target và vật che. `occlusion_status`: **1** = target này đứng trước và che xe `occlusion_id` (bản thân không bị che), **0** = target bị xe `occlusion_id` che, **-1** = bị nền/vật cản che (`occlusion_id` = 0). Nghĩa này suy ra từ dữ liệu, xem mục "Kiểm tra bổ sung". |
| `attribute/@truncation_ratio` | Tỷ lệ xe bị cắt ở biên ảnh. |
| `ignored_region` | Hình chữ nhật cấp video. Xe trong đó có thể thiếu nhãn, nhưng cũng có xe **đã** được gán nhãn nằm trong vùng này. |
| `sequence_attribute` | Thời tiết ở khóa `sence_weather` (cách viết gốc) và trạng thái camera ở `camera_state`. |

## Kết quả audit và EDA trên lab2

Số liệu dưới đây được tính trực tiếp từ bản dữ liệu đang có. Mỗi box là một
lần xe xuất hiện trong một frame. Số track là số ID phân biệt trong từng video
cộng lại. EDA dùng ngưỡng diện tích 32² và 96² px². Paper UA-DETRAC dùng
ngưỡng 50 và 150 pixel trên căn bậc hai của diện tích, nên tỷ lệ các nhóm kích
thước sẽ khác. [Paper benchmark, mục 2.1](https://faculty.ucmerced.edu/mhyang/papers/cviu2020_detrac.pdf#page=4)

| Chỉ tiêu | Train | Test |
| --- | ---: | ---: |
| Video | 60 | 40 |
| JPEG | 83.791 | 56.340 |
| Frame có bản ghi XML | 82.085 | 56.167 |
| JPEG thiếu bản ghi XML | 1.706 | 173 |
| Frame XML không có ảnh | 0 | 0 |
| Frame XML có 0 target | 0 | 0 |
| Box | 598.281 | 675.774 |
| Track | 5.952 | 2.337 |
| Video có vùng ignore | 55 | 40 |
| Box lệch biên tối đa 1 px | 49.228 | 80.953 |
| Truncation ratio ngoài [0, 1] | 14 | 0 |

Tất cả JPEG có header đọc được và kích thước 960 × 540. Giải mã đầy đủ cả
140.131 JPEG (`.venv/bin/python scripts/audit_ua_detrac.py`) không có ảnh hỏng. Không phát hiện video
trùng giữa hai split, frame XML lặp, ID lặp trong frame, lớp lạ, box xe có
kích thước không hợp lệ hay box xe lệch biên quá 1 px. Có 36 vùng overlap
train và 17 vùng overlap test không giao với ảnh theo lưới tọa độ audit. Trong số JPEG thiếu bản ghi, train có 1.422 ảnh nằm
giữa các frame có nhãn và 284 ảnh sau frame XML cuối của video. Test có 167
ảnh nằm giữa và 6 ảnh ở cuối. Các ảnh này nhiều khả năng là **frame không có
xe được gán nhãn** (đường vắng), không phải frame quên gán nhãn: xem mục
"Kiểm tra bổ sung". Khi chạy tracker, vẫn giữ ảnh liên tục và đánh giá trên
phần có GT theo protocol đã chốt.

Đã xem overlay trên 9 frame train từ 9 video. Box nhìn chung bám đúng xe,
kể cả cảnh đông, xe xa và xe cắt biên. Vùng ignore có thể phủ các xe đứng ven
đường, còn vùng overlap có thể phủ phần xe bị dải phân cách che.

| Phân bố theo số box | Train | Train stride 10 | Test |
| --- | ---: | ---: | ---: |
| Car | 84,22% | 84,29% | 81,17% |
| Van | 9,54% | 9,60% | 5,70% |
| Bus | 5,62% | 5,49% | 10,62% |
| Others | 0,62% | 0,62% | 2,50% |
| Xe nhỏ, ngưỡng COCO (diện tích < 32² px²) | 13,03% | 13,49% | 6,87% |
| Xe nhỏ, ngưỡng DETRAC (√diện tích < 50 px) | 37,16% | 37,56% | 32,49% |
| Bị che một phần (0, 0,5] | 11,85% | 11,73% | 11,30% |
| Bị che nặng > 0,5 | 7,60% | 7,58% | 3,77% |
| Bị che bởi xe / bởi nền | 6,64% / 12,50% | 6,53% / 12,47% | 12,54% / 2,35% |
| Có vùng overlap bất kỳ (cờ cũ, **không** phải tỷ lệ bị che) | 25,07% | 24,91% | 33,32% |
| ≥ 50% diện tích box nằm trong ignored region | 4,10% | 4,56% | 7,21% |
| Truncation trên 0,5 | 4,10% | 5,73% | 4,79% |

- **Lệch lớp và độ khó giữa hai split.** Train chỉ có 3.726 box `others`.
  Test có khoảng 12,03 box/frame so với 7,29 ở train. Báo AP riêng từng lớp
  và theo nhóm khó kèm số mẫu để thấy các khác biệt có thể bị mAP che khuất.
- **Stride 10 là cấu hình chạy thử hợp lý.** Giữ 8.232 frame và 62.086 box
  trên cả 60 video train (sau khi tách validation sẽ ít hơn). Tỷ lệ lớp, kích
  thước và mức che khuất gần với train đầy đủ. Nhóm truncation trên 0,5 tăng
  1,63 điểm phần trăm: box cắt biên chỉ xuất hiện vài frame khi xe vào/ra khung
  nên dao động theo frame được chọn. Đây là nhiễu lấy mẫu; script chuyển nhãn
  sẽ in lại tỷ lệ sau khi chia train/val.
- **Che khuất khác nhau giữa hai split.** Train bị che chủ yếu bởi nền (cây,
  cột, dải phân cách, 12,50%), test chủ yếu bởi xe khác (12,54%). Che nặng ở
  train (7,60%) gấp đôi test (3,77%). Cần báo kết quả theo nguồn che và mức che.
- **Điều kiện quay.** Train có 19 cloudy, 16 night, 15 sunny và 10 rainy.
  Test có 11 cloudy, 12 night, 8 sunny và 9 rainy. Nhãn camera `unstable`
  chiếm 38/60 video train và 9/40 video test.

## Tiền xử lý trước baseline

**Giữ JPEG gốc.** Việc chính là chuẩn hóa nhãn và chuẩn bị split. Resize/letterbox
và augmentation có thể làm trong dataloader để ảnh và box biến đổi cùng nhau.
Ghi lại độ phân giải đầu vào và kiểm tra tác động tới xe nhỏ trước khi dùng cho
benchmark.

1. **Tạo manifest theo video.** Giữ test chính thức làm holdout. Tách validation
   từ train theo video, ưu tiên nhóm theo camera/địa điểm nếu có mapping đáng tin.
   Lưu danh sách video cố định và xem độ phủ lớp, thời tiết, mật độ. Chỉ đưa
   ảnh có bản ghi XML vào tập detection có giám sát, khớp với toolkit chính
   thức. 1.879 ảnh không có bản ghi chủ yếu là frame vắng xe (mục "Kiểm tra
   bổ sung", ý 5); để riêng, có thể dùng làm ảnh nền ở thí nghiệm riêng.
2. **Dùng một parser chung rồi xuất COCO JSON và YOLO TXT.** Lưu tọa độ gốc. Khi
   xuất, clip box về biên ảnh, log số lượng bị clip và loại box nếu phần giao
   còn lại rỗng. COCO dùng `[x, y, w, h]` tính theo pixel; YOLO dùng tâm
   `x, y` và kích thước chuẩn hóa theo chiều rộng/cao ảnh. Dùng cùng mapping
   lớp và tập ảnh ở cả hai bản xuất. Vẽ lại vài frame từ nhãn đã chuyển và kiểm
   tra parser đọc được cả frame rỗng nếu gặp ở dữ liệu khác.
3. **Giữ metadata nghiên cứu.** Lưu ID track, vùng overlap, truncation, ignored
   region, video và số frame trong manifest hoặc file metadata. YOLO TXT chỉ
   chứa lớp và box. Đánh dấu 14 giá trị truncation sai là thiếu trong các
   phân tích theo truncation, giữ detection box nếu hình học hợp lệ. Tạm giữ bốn lớp cho baseline ban đầu để đo kết quả từng lớp.
   Nếu cần gộp, xác định mapping và mục tiêu đánh giá trước khi so mô hình.
4. **Chốt quy tắc ignore trước benchmark.** Áp dụng cùng quy tắc ở evaluator
   cho cả bốn detector và ghi rõ nó khác protocol UA-DETRAC gốc ở đâu nếu dùng
   mAP COCO. Với train, kiểm tra framework hỗ trợ ignore loss ra sao. Nếu dùng
   chung cách che vùng, kiểm tra các GT box giao với vùng che để tránh đưa nhãn
   cho xe đã bị che mất. Việc tô vùng trên ảnh và việc bỏ qua dự đoán khi chấm
   là hai thiết lập cần ghi rõ. Paper cũng mô tả việc bỏ box truncation trên
   50% khi train. Nếu áp dụng, chốt cùng quy tắc cho cả bốn mô hình và kiểm tra
   cách xử lý xe còn nhìn thấy nhưng đã bị bỏ nhãn.
   [Paper benchmark, mục 2.1](https://faculty.ucmerced.edu/mhyang/papers/cviu2020_detrac.pdf#page=4)
5. **Lấy mẫu chỉ cho train detection.** Có thể dùng stride 10 để chạy thử
   pipeline rồi quyết định ngân sách train. So phân bố lớp, kích cỡ và độ khó
   sau khi chọn validation thực tế. Giữ chuỗi frame liên tục để đánh giá
   tracking/đếm xe. Mọi detector dùng cùng tập frame khi báo benchmark.

## Kiểm tra bổ sung (2026-11-23)

Toolkit chính thức (`DETRAC-MOT-toolkit.zip`, Google Drive của tác giả) được
tải vào `data/raw/UA-DETRAC/toolkit/` (không commit). Phần chấm AP là file
`.exe` đóng; phần mã MATLAB mở cho biết cách xử lý ignored region.

1. **Nghĩa của `occlusion_status`.** Toolkit không ghi nghĩa. Suy ra từ dữ liệu:
   `occlusion_id` của status 0 và 1 luôn là ID của một xe khác trong cùng frame
   (139.227 và 231.881 vùng), status -1 luôn có `occlusion_id` = 0 (93.794
   vùng). Với 20 video train đầu, so cạnh dưới box (xe gần camera có cạnh dưới
   thấp hơn trong ảnh): status 1 thì chính target gần camera hơn ở 13.926/14.025
   cặp, status 0 thì xe kia gần camera hơn ở 8.990/9.164 cặp. Đã vẽ kiểm tra
   MVI_20011 frame 1: target 3 (status 1, `occlusion_id` 5) là xe phía trước,
   xe 5 phía sau bị che. Vì vậy **status 1 không phải bị che**. Cờ cũ "có
   overlap" (25,07% train) đếm cả xe đang che xe khác và làm sai tỷ lệ che khuất.
2. **Mức che khuất.** Tỷ lệ che = diện tích hợp các vùng status 0/-1 nằm trong
   box (raster 1 px) / diện tích box. Theo paper: partial 1–50%, heavy > 50%.
   Có 16 box train và 6 box test có vùng che nhưng vùng không giao box, được
   tính là không che.
3. **Ignored region.** `evaluation/dropDetections.m` bỏ **detection** có ≥ 50%
   diện tích nằm trong hợp các ignored region trước khi tính AP. Mã mở không
   cho thấy GT trong vùng ignore được xử lý thế nào. Thực tế có 4,10% box GT
   train và 7,21% box GT test nằm ≥ 50% trong vùng ignore. Nếu chấm như toolkit
   (bỏ detection, giữ GT) thì các GT này gần như chắc chắn thành false negative.
   Đề xuất cho evaluator dùng chung: đánh dấu các GT này là *ignore*
   (`iscrowd`/ignore trong COCO eval) và bỏ detection ≥ 50% trong vùng, rồi ghi
   rõ đây là điểm khác protocol gốc. Với train, không bỏ các GT này nếu không tô
   vùng ignore trên ảnh, để mô hình không học rằng xe nhìn thấy là nền.
4. **Định nghĩa xe nhỏ.** Ngưỡng COCO trên ảnh gốc cho 13,03% box train là
   small; ngưỡng DETRAC (√diện tích < 50 px) cho 37,16%. Kích thước hiệu dụng
   còn giảm nếu resize đầu vào (960 → 640 giảm cạnh 1,5 lần). Cần chốt **một**
   định nghĩa chính, tính trên toạ độ ảnh gốc, dùng chung cho cả bốn mô hình.
5. **1.879 JPEG thiếu XML.** Nằm trong 18/100 video, thành các đoạn liên tục
   (MVI_39811 thiếu 570 frame, MVI_39761 thiếu 337). XML không bao giờ chứa frame
   0 target, và 47/56 frame có nhãn ngay cạnh một đoạn thiếu chỉ có 1 xe. Bốn
   frame thiếu được mở xem chỉ có đường vắng, xe đỗ, xe ở xa trong vùng ignore
   và xe hai bánh (không thuộc lớp được gán). Kết luận: chủ yếu là frame vắng
   xe được bỏ khỏi XML. Hai đoạn bắt đầu khi frame trước còn 4 và 8 xe có thể là
   thiếu nhãn thật. Mặc định chỉ dùng frame có trong XML cho detection (khớp
   toolkit); có thể thêm frame vắng làm ảnh nền ở thí nghiệm riêng.
6. **Lẫn cảnh khi tách validation.** Không có mapping camera chính thức. Đã
   dựng ảnh nền trung vị (25 frame/video, loại xe chạy qua) cho cả 100 video và
   so bằng mắt. Nhiều video train cùng một vị trí quay; kết quả nhóm là 19 nhóm
   cảnh trong [`configs/ua_detrac_split.json`](../configs/ua_detrac_split.json).
   Gộp theo hướng thận trọng: nhóm G11 gồm 16 video đường cao tốc có tường cách
   âm và dải cây; có thể là vài vị trí camera khác nhau trên cùng tuyến nhưng
   không phân biệt chắc được nên coi là một nhóm. 40 video test là các cảnh khác
   (phần lớn là ngã tư), không thấy cảnh nào trùng train.

Mức che, nguồn che, kích thước DETRAC và tỷ lệ nằm trong vùng ignore được
tính trong `scripts/audit_ua_detrac.py` và hiển thị ở notebook.

## EDA chi tiết (2026-11-23)

Số liệu từ mục "Phân tích chi tiết" của notebook (bảng box/frame/video tạo bởi
`scripts/ua_detrac_tables.py`). Xe nhỏ theo ngưỡng DETRAC (√diện tích < 50 px)
trừ khi ghi khác. Các nhận định "nhìn bằng mắt" dựa trên 32 + 32 crop ngẫu nhiên
và 8 frame ngẫu nhiên của train, chưa phải rà soát định lượng.

### 1. Kích thước và độ phân giải đầu vào

- Trung vị √diện tích khoảng 62 px (train) và 64 px (test). Cạnh ngắn của box
  hiếm khi dưới 16 px trên ảnh gốc (1,16% train, 0,46% test). Tức là "xe nhỏ"
  của UA-DETRAC chủ yếu ở mức 20–50 px, **không phải xe cực nhỏ** như dữ liệu
  drone. Crop ngẫu nhiên cho thấy đa số xe nhỏ vẫn nhận rõ được bằng mắt.
- **Tỷ lệ xe nhỏ phụ thuộc mạnh vào độ phân giải đưa vào mô hình.** Theo ngưỡng
  COCO (< 32 px sau resize): 34,8% box train / 29,1% box test nếu cạnh dài về
  640 (kiểu YOLO); 13,0% / 6,9% ở ảnh gốc; 3,0% / 1,3% nếu cạnh ngắn về 800
  (kiểu Faster R-CNN/FCOS/DETR). So sánh bốn kiến trúc với độ phân giải mặc định
  khác nhau sẽ lẫn hiệu ứng độ phân giải với hiệu ứng kiến trúc. Cần chốt độ
  phân giải đầu vào như một biến kiểm soát, và định nghĩa nhóm xe nhỏ trên
  **toạ độ ảnh gốc**.
- Tỷ lệ w/h: trung vị 1,4 (train) và 1,6 (test). Test có nhiều xe nhìn ngang
  hơn (w/h ≈ 2). Bus và others lớn hơn hẳn car/van.

### 2. Phối cảnh

Camera đặt cao nên xe nhỏ tập trung ở phần trên ảnh: dải `cy` < 100 px có
74% box train là xe nhỏ, dải `cy` > 300 px gần như không có. Truncation tập
trung ở mép dưới (51–57% box có `cy` > 400 bị cắt biên). Các cải tiến theo vùng
(tiling, crop/phóng to vùng xa) có cơ sở từ phân bố này.

### 3. Tương quan giữa nhóm khó

- **Quan hệ giữa xe nhỏ và che nặng đảo chiều giữa hai split** (ngưỡng DETRAC).
  Train: xe nhỏ ít bị che nặng hơn xe cỡ trung (5,0% so với 10,2%), vì nhóm
  medium chứa phần lớn box bị nền che nặng. Test: ngược lại (5,8% so với 3,2%).
  Hai nhóm khó chồng lên nhau một phần; cần báo AP riêng cho từng nhóm và nhóm giao.
- Car chiếm 91% (train) và 94% (test) số xe nhỏ; chỉ 2–3% box bus là xe nhỏ. AP xe nhỏ thực chất
  là AP của car và van ở xa.
- Nguồn che khác nhau theo kích thước: ở test, xe nhỏ bị che gần như toàn bộ
  bởi xe khác (16,0% vehicle, 0,4% nền); ở train, nền chiếm phần lớn ở nhóm medium.

### 4. Đặc điểm nhãn che khuất (quan sát trên crop)

- **Box là amodal**: box bao cả phần xe bị cây, cột, lan can che, không chỉ
  phần nhìn thấy. Detector phải đoán phạm vi đầy đủ của xe bị che; điều này
  ảnh hưởng IoU với GT của các dự đoán chỉ bao phần nhìn thấy.
- Vùng che là hình chữ nhật. Với vật cản mảnh hoặc nhìn xuyên được (cột, lan can,
  cầu thang), tỷ lệ che tính theo diện tích **cao hơn mức che thực tế** (ví dụ
  MVI_39801 #33, occ 0,95 sau một cột mảnh; MVI_40172 #102, occ 1,00 sau lan can).
  "Heavy" vì vậy là cận trên; khi phân tích lỗi nên tách theo nguồn che.
- Bị che nặng tập trung vào ít video: video nhiều nhất chiếm 18% (train,
  MVI_40172) và 20% (test, MVI_40761) số box heavy; 3 video đầu chiếm 34% và 45%.
  Kết luận về xe bị che nặng dễ bị vài cảnh chi phối, cần báo kèm số video.

### 5. Mật độ, chồng lấp và NMS

- Tối đa 27 box/frame (train) và 41 (test), nên số query 100 của DETR là đủ.
- Chồng lấp giữa hai box GT thấp: IoU > 0,5 chỉ ở 0,03% box train và 0,44% box
  test (0,59% xe nhỏ test). NMS ở ngưỡng 0,5–0,7 hiếm khi xoá nhầm xe thật do
  GT trùng nhau. Giả thuyết "DETR hơn nhờ không dùng NMS" vì vậy chỉ có thể đúng
  với một phần rất nhỏ box; cần kiểm chứng trước khi đưa vào lập luận.
- Box bị che bởi nền gần như không chồng box khác (trung vị max IoU = 0 ở train).
  "Che khuất" ở UA-DETRAC phần lớn không phải bài toán xe chồng xe.

### 6. Phân bố theo video

- 10 video chiếm 38% box train và 46% box test; với xe nhỏ là 49% và 63%.
- Một video có thể mang đặc điểm cực đoan: MVI_40172 có 45% box bị che nặng,
  MVI_40191 có 62% xe nhỏ. AP gộp theo box bị video đông xe chi phối; nên báo
  thêm trung bình theo video hoặc khoảng tin cậy bootstrap theo video.

### 7. Điều kiện quay

- Night ở test có tỷ lệ che cao nhất (23%) và ít xe nhỏ nhất (19,5%); sunny ở
  train có nhiều xe nhỏ nhất (56%). Thời tiết lẫn với cảnh quay, nên không quy
  khác biệt AP theo thời tiết cho riêng ánh sáng.
- Độ sáng xác nhận nhãn night: mức xám trung vị theo video khoảng 88 (test) và
  97 (train) so với 116–121 ở nhóm khác. Night train có khoảng rộng (57–112):
  một số video "night" thực chất là chạng vạng có đèn đường.

### 8. Track, lưu lượng và xe dừng

- Track ở test dài hơn nhiều (trung vị 166 frame so với 71 ở train), thuộc tính
  `speed` thấp hơn (trung vị 0,85 so với 3,29).
- **45,5% box test là xe đang dừng**, so với 16,7% ở train. Định nghĩa: trong
  các box mà cùng track còn xuất hiện 25 frame (1 giây) sau, IoU giữa hai box > 0,7.
  Tính trên toàn bộ box (kể cả box không còn sau 1 giây) thì là 41,6% và 12,7%. Test chứa nhiều cảnh ùn tắc hơn hẳn. Đây là một khác biệt
  miền giữa hai split, và là điểm cần lưu ý cho phần ước lượng hàng chờ.
- 21,5% track train và 28,4% track test **bắt đầu giữa ảnh** (không ở biên, không
  trong ignored region). Phần lớn là xe ở xa vừa đủ lớn để được gán nhãn (khoảng
  16% số track bắt đầu khi xe còn nhỏ), số ít bắt đầu khi đang bị che. Đếm xe bằng
  ID cần vạch đếm đặt ở vùng xe đã đủ lớn, không dùng "số ID xuất hiện".
- Không có track đổi lớp và không có frame khuyết trong track.

### 9. Lấy mẫu theo thời gian

- IoU của cùng một xe giữa frame t và t + k (tập train) có trung vị 0,86 (k = 1),
  0,49 (k = 5), 0,24 (k = 10). Frame liền nhau gần như trùng; stride 5–10 bỏ phần lặp mà vẫn
  giữ ≥ 99,6% track train có ít nhất một box.
- Stride 10 giữ 23.322 box nhỏ và 4.708 box che nặng ở train. Stride 25 giữ 98%
  track nhưng chỉ còn 1.866 box che nặng. Chọn stride cần cân nhắc số mẫu của
  nhóm khó, không chỉ số frame.

### 10. Ignored region

Diện tích ignored region trung vị 7,7% ảnh (train) và 13,8% (test). **16,5% xe
nhỏ trong test có ≥ 50% diện tích nằm trong ignored region** (train 9,0%), so
với 3,1% xe cỡ trung. Quy tắc xử lý GT trong vùng ignore vì vậy ảnh hưởng mạnh
nhất đến chính AP xe nhỏ, cần chốt trước khi báo bất kỳ kết quả xe nhỏ nào.

### Hệ quả cho các quyết định còn mở

1. Chốt độ phân giải đầu vào cho benchmark và tính nhóm xe nhỏ trên ảnh gốc.
2. Chốt quy tắc ignore trước khi báo AP xe nhỏ (mục 10).
3. Báo kết quả theo nhóm kèm số box và số video; cân nhắc bootstrap theo video.
4. Tách phân tích che khuất theo nguồn che (xe / nền) vì hai cơ chế khác nhau.
5. Ghi rõ train và test khác nhau về mật độ, xe dừng và nguồn che; validation
   lấy từ train sẽ không phản ánh hết độ khó của test.

### Chưa làm

- ~~Rà soát thủ công thiếu nhãn~~ Đã làm 2026-11-23 trên 12 frame train ngẫu
  nhiên (seed 2026, 12 video khác nhau, 88 box GT), vẽ GT và ignored region:
  không thấy xe rõ ràng nào ở giữa ảnh, ngoài vùng ignore, bị thiếu nhãn. Có 2–3
  xe **ở mép ảnh, đang vào/ra khung** chưa được gán nhãn (MVI_40201 f770 mép
  phải, MVI_63561 f1202 góc trên phải, MVI_40162 f628 mép dưới). Khớp với việc
  21,5% track bắt đầu khi xe đã vào trong ảnh. Hệ quả: dự đoán đúng ở mép ảnh có
  thể bị tính FP; khi phân tích lỗi nên tách FP ở dải mép ảnh. Mẫu nhỏ, chỉ là
  ước lượng định tính (cỡ vài % số xe, tập trung ở mép).
- Thuộc tính `orientation` và `speed` không có đơn vị trong tài liệu chính thức,
  chỉ dùng để so sánh tương đối.

## Quyết định dữ liệu v1 (2026-11-23)

Chốt dựa trên các mục ở trên. Mọi detector dùng chung các quy tắc này; thay
đổi nào sau này phải tăng phiên bản (v2, …) và ghi lý do. File máy đọc:
[`configs/ua_detrac_split.json`](../configs/ua_detrac_split.json).

| # | Quyết định | Lý do chính |
| --- | --- | --- |
| D1 | **Giữ 4 lớp** `car`, `van`, `bus`, `others`. | Báo được AP theo lớp; gộp lớp chỉ làm ở phân tích phụ. `others` rất ít ở train (313 box sau lấy mẫu) nên AP của lớp này chỉ mang tính tham khảo. |
| D2 | **Validation = 6 nhóm cảnh, 8 video**: G03, G06, G10, G13, G17, G19 (MVI_39781, 40131, 40191, 40192, 40752, 40991, 40992, 63544). Test chính thức giữ làm holdout. | Lấy trọn nhóm cảnh để tránh lẫn cảnh. Chọn bằng tìm kiếm tổ hợp trên các nhóm (loại G01, G11 vì quá lớn): 14–20% box train, có cloudy/rainy/night, tỷ lệ xe nhỏ và lớp gần train. Không có sunny: video sunny chỉ nằm trong G01 và G11. |
| D3 | **Chỉ dùng frame có trong XML.** Train và val lấy frame 1, 11, 21, … (stride 10) cho giai đoạn chạy thử; test dùng toàn bộ 56.167 frame. | Khớp toolkit; frame liền kề gần trùng (mục 9). Stride train chính thức (5 hay 10) chốt theo ngân sách GPU, áp dụng chung cho mọi detector. |
| D4 | **Xe nhỏ (định nghĩa chính) = ngưỡng COCO trên toạ độ ảnh gốc 960 × 540**: small < 32² px², medium < 96² px², large ≥ 96² px². Báo thêm ngưỡng DETRAC (√diện tích < 50 / ≤ 150 px) như kết quả phụ. | Khớp `pycocotools` (AP_S/M/L) và literature COCO; tính trên ảnh gốc nên không phụ thuộc độ phân giải đầu vào của từng mô hình. Độ phân giải đầu vào là biến kiểm soát riêng. |
| D5 | **Che khuất = tỷ lệ diện tích box bị phủ bởi hợp các vùng `occlusion_status` 0 và -1.** none = 0, partial (0; 0,5], heavy > 0,5. Báo thêm theo nguồn che (xe / nền). | Status 1 là xe đang che xe khác (mục "Kiểm tra bổ sung", ý 1). Heavy là cận trên với vật che mảnh (mục 4 phần EDA chi tiết). |
| D6 | **Ignore khi đánh giá:** bỏ detection có ≥ 50% diện tích trong hợp ignored region (như toolkit); GT có ≥ 50% diện tích trong vùng được đánh dấu *ignore* (không tính TP/FN, detection khớp với nó không tính FP). Ghi rõ đây là điểm khác protocol gốc. | Tránh phạt mô hình vì xe đã có nhãn nhưng nằm trong vùng mà detection bị bỏ (4,1% GT train, 7,2% GT test, 16,5% xe nhỏ test). |
| D7 | **Ignore khi train:** tô vùng ignore bằng màu xám trung bình trên ảnh train và bỏ GT có ≥ 50% diện tích trong vùng; GT giao một phần được giữ. Val/test dùng ảnh gốc. | Xe trong vùng ignore thường không có nhãn; không che thì mô hình học rằng xe ở xa/đỗ ven đường là nền, làm giảm recall xe nhỏ. Cách này không phụ thuộc framework (làm trên ảnh). Hiệu quả của D7 có thể kiểm tra bằng một ablation (có/không tô). |
| D8 | **Giữ box truncation > 0,5** khi train (paper bỏ). Clip box về biên ảnh; 14 giá trị truncation ngoài [0, 1] coi là thiếu trong phân tích. | Đơn giản, không bỏ xe còn nhìn thấy ở mép ảnh. Ghi là khác paper. |

Phân bố sau khi chia (stride 10 cho train/val, toàn bộ cho test):

| | Train | Val | Test |
| --- | ---: | ---: | ---: |
| Video | 52 | 8 | 40 |
| Frame dùng | 6.731 | 1.501 | 56.167 |
| Box | 49.885 | 12.201 | 675.774 |
| Car / van / bus / others | 84,2 / 9,5 / 5,7 / 0,6% | 84,5 / 10,1 / 4,8 / 0,6% | 81,2 / 5,7 / 10,6 / 2,5% |
| Box `others` | 313 | 72 | 16.915 |
| Xe nhỏ COCO / DETRAC | 13,4 / 35,6% | 14,0 / 45,5% | 6,9 / 32,5% |
| Che một phần / nặng | 12,6 / 8,0% | 8,1 / 5,8% | 11,3 / 3,8% |
| Box che nặng | 4.005 | 703 | 25.492 |
| Truncation > 0,5 | 6,3% | 3,4% | 4,8% |
| GT ≥ 50% trong vùng ignore | 4,7% | 4,2% | 7,2% |
| Thời tiết (video) | cloudy 16, sunny 15, night 12, rainy 9 | night 4, cloudy 3, rainy 1 | night 12, cloudy 11, rainy 9, sunny 8 |

Giới hạn cần nhớ khi đọc kết quả: val không có sunny, chỉ 8 video và 72 box
`others`, nên chỉ dùng để chọn checkpoint/siêu tham số, không dùng để kết luận
theo thời tiết hay theo lớp `others`. Test khác train về mật độ, xe dừng, tỷ
lệ bus/others và nguồn che (mục 8 và phần "Che khuất khác nhau giữa hai split").

## Tái lập

Mở [notebook EDA](../notebooks/ua_detrac_eda.ipynb) theo [README](../README.md).
Notebook thống kê toàn bộ XML và so sánh với train lấy mỗi 10 frame. Các ảnh
minh họa chỉ lấy từ train và hiển thị khi chạy notebook. Audit đọc header JPEG
toàn bộ và giải mã đầy đủ các ảnh được chọn để vẽ. Giải mã đầy đủ mọi JPEG:
`.venv/bin/python scripts/audit_ua_detrac.py --workers 16` (khoảng vài phút).
Mục "EDA chi tiết" dùng `.venv/bin/python -m scripts.ua_detrac_tables` (khoảng 20 giây)
để tạo bảng phẳng; notebook tự tạo nếu chưa có cache.
