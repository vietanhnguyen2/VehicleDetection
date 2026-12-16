# Khảo sát các bộ dữ liệu phát hiện phương tiện có lớp xe máy (Motorbike / Two-Wheeler)

- **Ngày khảo sát:** 2026-12-06
- **Mục tiêu:** Tìm các bộ dữ liệu nổi tiếng, có độ tin cậy học thuật cao và có nhãn **xe máy (`motorcycle` / `motor` / `motorcyclist`)** để cân nhắc bổ sung hoặc đối chiếu cùng **UA-DETRAC** cho đề tài *Real-Time Vehicle Detection and Counting for Adaptive Traffic Signal Control* (đặc biệt gắn với bối cảnh giao thông Việt Nam nhiều xe máy và mục tiêu phát hiện **xe nhỏ / xe bị che khuất**).
- **Chiến lược tra cứu:** Truy xuất nguồn sơ cấp (paper CVPR / CVPRW / ECCV / WACV / IEEE TIP / IEEE TPAMI / IEEE ITSC, trang chủ dataset và kho mã nguồn GitHub chính thức) cho 4 nhóm góc nhìn camera: *(1) camera giao thông cố định (CCTV/giao lộ)*, *(2) dữ liệu giao thông Việt Nam*, *(3) drone/UAV*, và *(4) dashcam gắn trên xe*. Không đưa số liệu suy đoán; các điểm chưa xác minh về số lượng box cụ thể hoặc giấy phép tải về được ghi rõ.

---

## 1. Phân loại theo góc nhìn camera (Taxonomy)

Góc nhìn camera là yếu tố quyết định khi chọn dữ liệu cho bài toán **đèn giao thông thông minh**:

| Nhóm góc nhìn | Đặc điểm hình học | Mức độ sát bài toán camera đèn giao thông |
| --- | --- | --- |
| **Camera cố định ven đường / giao lộ (Roadside CCTV)** | Góc nhìn cao cố định, phối cảnh ổn định, nền ít đổi, phù hợp đếm qua vạch & ước lượng hàng chờ | **Cao nhất** (đúng domain hệ thống) |
| **Drone / UAV (Aerial)** | Nhìn từ trên cao, mật độ xe nhỏ & xe máy dày đặc, nhưng camera di chuyển & góc chúc đứng hơn CCTV | **Trung bình** (rất mạnh để benchmark xe nhỏ/che khuất, khác góc camera cố định) |
| **Dashcam gắn trên xe (Ego-vehicle)** | Góc ngang tầm mắt, camera di chuyển liên tục theo xe | **Thấp cho triển khai CCTV**, nhưng hữu ích về mật độ xe máy dày (đặc biệt IDD) |

---

## 2. Bảng tổng hợp các bộ dữ liệu nổi tiếng có xe máy

### Nhóm A — Camera giao thông cố định / Giao lộ (Roadside & Intersection CCTV)

| Dataset | Nguồn / Venue chính thức | Quy mô | Lớp xe máy & danh sách lớp chính | Video / Track ID | Metadata che khuất | Điểm mạnh & Hạn chế cho đề tài |
| --- | --- | --- | --- | --- | --- | --- |
| **MIO-TCD (Localization)** | Luo et al., *IEEE TIP 2018* & *CVPRW 2017* — [tcd.miovision.com](https://tcd.miovision.com/) | **137,743** ảnh full-frame localization (+ 648,959 ảnh crop phân loại) từ hàng nghìn camera giao thông Mỹ/Canada | Có **`motorcycle`** & **`bicycle`** (11 lớp: car, pickup truck, single unit truck, articulated truck, bus, work van, motorcycle, bicycle, pedestrian, non-motorized vehicle, motorized vehicle) | Không (ảnh trích rời, không có track ID liên tục) | Không có `occlusion_ratio` chi tiết | **Rất nổi tiếng**, đúng góc nhìn CCTV giao thông đa dạng thời tiết/ánh sáng. **Hạn chế:** giao thông Bắc Mỹ nên tỷ lệ xe máy thấp hơn VN; không có chuỗi video liên tục để làm tracking/đếm xe. |
| **Rope3D** | Ye et al., *CVPR 2022* (Baidu / Tsinghua AIR) — [rope3d-dataset-tools](https://github.com/liyingying0113/rope3d-dataset-tools) | **50,000** ảnh camera cố định trên cột giao lộ, **>1.5M** box 2D+3D | Có **`motorcyclist`** & **`cyclist`** (13 lớp gồm car, van, truck, bus, pedestrian, cyclist, motorcyclist, tricyclist, …) | Chủ yếu đơn frame (xem V2X-Seq cho chuỗi video) | Có thuộc tính che khuất/cắt biên trong chuẩn 3D/2D | Đúng góc nhìn cột đèn giao lộ đô thị châu Á, mật độ xe hai bánh cao, có cả 2D và 3D box. **Hạn chế:** portal tải về gốc ở Trung Quốc (BAAI/Baidu) có thể cần đăng ký; cần chuyển đổi format nhãn sang 2D chuẩn dự án. |
| **DAIR-V2X-I & V2X-Seq** | Yu et al., *CVPR 2022* & *CVPR 2023* (Tsinghua AIR / Baidu) — [AIR-THU/DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X), [DAIR-V2X-Seq](https://github.com/AIR-THU/DAIR-V2X-Seq) | **>71,000** frame (gồm nhánh hạ tầng cố định `DAIR-V2X-I` và chuỗi tuần tự `V2X-Seq`) | Có **`motorcyclist`**, **`cyclist`**, **`tricyclist`** (15 lớp giao thông đô thị) | Có (`V2X-Seq` có chuỗi video & trajectory) | Có mức che khuất/truncation theo khung 3D | Rất nổi tiếng ở mảng perception giao lộ cố định + chuỗi video tracking; có nhiều xe hai bánh đô thị châu Á. **Hạn chế:** dung lượng lớn, nguồn tải chính qua hạ tầng nội địa Trung Quốc, cần script trích 2D bbox từ nhãn V2X. |
| **TUMTraf-I (Intersection)** | Zimmer et al., *IEEE ITSC 2023* (Best Student Paper, TU Munich) — [tum-traffic-dataset-dev-kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit) | **4,800** ảnh đồng bộ từ 2 camera giàn cao giao lộ, **>57,400** box | Có **`motorcycle`** & **`bicycle`** (10 lớp giao thông đô thị) | Có (track ID theo OpenLABEL) | Có thuộc tính theo OpenLABEL | Đúng góc nhìn giàn camera giao lộ, có track ID và dev-kit GitHub rất sạch. **Hạn chế:** quy mô nhỏ (4,800 frame), giao thông Đức nên rất ít xe máy, nhãn gốc là 3D chiếu sang 2D. |
| **AI City Challenge Track 1 (2021) & Track 5 (2023/2024)** | NVIDIA AI City Challenge, *CVPRW 2021 / 2023 / 2024* — [aicitychallenge.org](https://www.aicitychallenge.org/) | Track 1 (2021): 31 clip (~9h, 10 fps, 20 góc camera, có cảnh giao thông đông xe máy kiểu TP.HCM). Track 5 (2023/2024): chuỗi CCTV người đi xe máy | Track 1: đếm đa lớp có **motorcycle**, car, bus, truck. Track 5: tập trung **motorcycle / rider** (phát hiện đội mũ bảo hiểm) | Có video CCTV thực tế | Không có `occlusion_ratio` chuẩn hóa như UA-DETRAC | Rất nổi tiếng trong cộng đồng ITS/CVPRW. **Lưu ý quan trọng:** Track 1 chính thức chủ yếu cấp video + vùng ROI/vạch đếm và đáp án đếm lượt, **không cấp sẵn bộ bounding box 2D từng frame** (các đội thi thường tự sinh pseudo-label/gán nhãn); Track 5 có bbox cho xe máy/người lái nhưng thiên về bài toán mũ bảo hiểm và phải gửi form xin truy cập. |

*(Lưu ý loại trừ đã xác minh: **CityCam / WebCamT** — CVPR 2017, 60,000 ảnh từ 212 webcam giao thông — **không có lớp xe máy**, chỉ có 10 lớp ô tô/xe tải/xe buýt/van/other vehicles.)*

---

### Nhóm B — Dữ liệu camera giao thông Việt Nam (Mật độ xe máy sát thực tế nhất)

| Dataset | Nguồn / Tổ chức | Đặc điểm & Lớp | Hạn chế cần lưu ý trước khi đưa vào paper |
| --- | --- | --- | --- |
| **SoICT Hackathon 2024 — Traffic Vehicle Detection (NAVER Track)** | Trường CNTT&TT — ĐH Bách khoa Hà Nội (HUST) & BKAI ([hust.edu.vn](https://hust.edu.vn/), mirror cộng đồng trên Roboflow `soict2024`) | Ảnh từ camera giao thông Việt Nam (cả ngày và đêm), 4 lớp phổ biến: **`motorbike`**, `car`, `bus`, `truck`; mật độ xe máy dày đặc, nhiều che khuất và ánh sáng đêm. | Dữ liệu cuộc thi (phân phối gốc qua `aihub.ml`); các bản mirror trên Roboflow cần **audit kỹ chất lượng nhãn, bản quyền và kiểm tra rò rỉ frame giữa train/val/test** trước khi dùng làm bằng chứng học thuật. |
| **UIT-VinaDeveS22** | ĐH Công nghệ Thông tin (UIT — ĐHQG TP.HCM), *Can Tho Univ. Journal of Science* | Dữ liệu CCTV giao thông đô thị Việt Nam nhiều xe máy (`motorbike`, `car`, `bus`, `truck`, `bicycle`), có che khuất và đa điều kiện thời tiết/ánh sáng. | Độ phổ biến quốc tế và khả năng tải mở trực tiếp thấp hơn các benchmark CVPR/TPAMI; cần xác minh điều khoản chia sẻ từ nhóm tác giả. |

---

### Nhóm C — Drone / UAV (Rất nổi tiếng cho xe nhỏ, che khuất & mật độ xe máy dày)

| Dataset | Nguồn / Venue chính thức | Quy mô | Lớp xe máy & danh sách lớp | Video / Track ID | Metadata che khuất | Điểm mạnh & Hạn chế |
| --- | --- | --- | --- | --- | --- | --- |
| **VisDrone-DET & VisDrone-VID/MOT** | Zhu et al., *IEEE TPAMI 2021* / *ECCV 2018–2020* (Tianjin Univ.) — [VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset) | **VisDrone-DET:** 10,209 ảnh (`6,471` train / `548` val / `1,610` test-dev / `1,580` test-challenge). **VisDrone-VID/MOT:** >260,000 frame video | Có **`motor`** (xe máy & xe gắn máy), `bicycle`, `tricycle`, `awning-tricycle`, `car`, `van`, `truck`, `bus`, `pedestrian`, `people` (10 lớp) | Có (`VisDrone-VID` / `MOT` có chuỗi video & track ID) | **Có nhãn `occlusion` và `truncation`** | **Một trong các benchmark nổi tiếng nhất thế giới** cho bài toán **vật thể nhỏ + che khuất nặng + mật độ xe máy cực dày**; cực dễ tải (GitHub/Kaggle), có sẵn split chuẩn và video tracking. **Hạn chế:** góc nhìn **drone trên không** (camera di chuyển, góc dốc cao), khác với camera cố định trên cột đèn giao thông. |

---

### Nhóm D — Autonomous Driving / Dashcam (Rất nổi tiếng, nhưng góc nhìn gắn trên xe)

| Dataset | Nguồn / Venue chính thức | Quy mô | Lớp xe máy & danh sách lớp | Điểm mạnh & Hạn chế |
| --- | --- | --- | --- | --- |
| **IDD-Detection (India Driving Dataset)** | Varma et al., *WACV 2019* (IIIT Hyderabad) — [idd.insaan.iiit.ac.in](https://idd.insaan.iiit.ac.in/) | Hàng chục nghìn ảnh đường phố Ấn Độ (giao thông hỗn hợp không phân làn) | Có **`motorcycle`**, `rider`, `bicycle`, `autorickshaw`, `car`, `bus`, `truck`, `person`, `traffic light`, `traffic sign` | **Mật độ và hành vi xe máy gần với giao thông Việt Nam nhất** trong các benchmark học thuật nổi tiếng. **Hạn chế:** góc nhìn **dashcam gắn trên xe**, không phải camera giao lộ cố định. |
| **BDD100K** | Yu et al., *CVPR 2020* (UC Berkeley) — [github.com/bdd100k/bdd100k](https://github.com/bdd100k/bdd100k) | **100,000** video (100k ảnh detection + nhánh MOT), có nhãn weather / time-of-day / occluded / truncated | Có **`motorcycle`**, `rider`, `bicycle`, `car`, `truck`, `bus`, `train`, `pedestrian`, `traffic light`, `traffic sign` (10 lớp) | Cực kỳ nổi tiếng, có đầy đủ thuộc tính `occluded`/`truncated` và nhánh MOT. **Hạn chế:** góc nhìn **dashcam**, bối cảnh Mỹ nên tỷ lệ xe máy rất thấp. |

---

## 3. So sánh nhanh & Gợi ý lựa chọn cho đề tài `VehicleDetection`

Dựa trên 4 mục tiêu proposal trong [`AGENTS.md`](../AGENTS.md) *(so sánh Faster R-CNN, FCOS, DETR, YOLO; tập trung xe nhỏ & che khuất; hướng tới đếm xe & điều khiển đèn thích ứng từ camera giao thông)*:

1. **Nếu muốn giữ đúng 100% góc nhìn camera giao thông cố định + uy tín học thuật quốc tế + dễ tải:**
   - **UA-DETRAC** *(đang làm, có nhãn `occlusion_ratio` & `occlusion_source` định lượng rất hiếm, video 25 fps)* **+ MIO-TCD (Localization)** *(137k ảnh CCTV cố định có `motorcycle`)*, **HOẶC**
   - **UA-DETRAC + Rope3D / DAIR-V2X-I** *(đúng camera cột giao lộ châu Á có `motorcyclist` mật độ cao, nếu chấp nhận công tải & chuyển format nhãn 2D)*.
2. **Nếu ưu tiên chứng minh mạnh nhất hiệu quả cải tiến cho *xe nhỏ + che khuất nặng + xe máy dày đặc* (viết paper rất dễ thuyết phục reviewer):**
   - **UA-DETRAC** *(camera giao thông cố định 25 fps cho benchmark 4 model + tracking/counting)* **+ VisDrone-DET** *(benchmark xe nhỏ & `motor` dày đặc cực kỳ nổi tiếng, có sẵn nhãn che khuất và dễ chạy trên Kaggle)*.
3. **Nếu ưu tiên sát bối cảnh thực tế Việt Nam nhất (nhiều xe máy chen chúc ở ngã tư, phục vụ cả demo đếm xe/điều khiển đèn):**
   - Giữ **UA-DETRAC** làm benchmark học thuật chuẩn có nhãn che khuất định lượng (RQ1–RQ3), và thêm **một tập giao thông Việt Nam có `motorbike`** (ví dụ dữ liệu **SoICT Hackathon 2024** sau khi audit sạch split/nhãn, hoặc một tập nhỏ tự gán nhãn từ camera giao lộ VN) cho **RQ4 (tổng quát hóa sang bối cảnh giao thông hỗn hợp VN)** và **RQ5 (đếm xe/điều khiển đèn)**.

> **Ghi chú kỷ luật nghiên cứu ([`AGENTS.md`](../AGENTS.md)):** Trước khi chốt thêm bất kỳ bộ dữ liệu nào ngoài UA-DETRAC, cần tải mẫu và chạy audit kiểm tra: *(a)* tỷ lệ lớp `motorcycle`/`motorbike`, *(b)* phân bố kích thước box trên ảnh gốc, *(c)* cách tách train/val/test theo camera/video để không bị data leakage, và *(d)* điều khoản giấy phép sử dụng cho báo cáo/paper.
