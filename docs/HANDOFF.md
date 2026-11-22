# Handoff — tiến độ và bước tiếp theo

File này dành cho người/agent tiếp nhận công việc. Context chung, mục tiêu và
nguyên tắc nghiên cứu nằm trong [`AGENTS.md`](../AGENTS.md); file này chỉ ghi
**đã làm gì, đang ở đâu, làm gì tiếp**. Cập nhật mỗi khi xong một bước hoặc
chốt một quyết định (ghi ngày, mới nhất ở trên cùng trong phần Nhật ký).

## Trạng thái nhanh

- **Giai đoạn hiện tại:** Bước 2 — hiểu data (chưa train gì).
- **Việc tiếp theo:** 2.1 Kiểm tra nhãn bằng mắt (xem mục "Kế hoạch").
- **Đang chờ người dùng:** không có.

## Quyết định đã chốt

| Ngày | Quyết định | Lý do |
| --- | --- | --- |
| 2026-11-22 | Dataset chính là **UA-DETRAC** (bản chính thức của tác giả) | Video từ camera cố định ở đường/giao lộ; có nhãn che khuất, truncation, thời tiết, ID xe (dùng được cho đếm xe); split train/test theo video có sẵn |
| 2026-11-22 | Tải và giữ **toàn bộ frame** (không lấy mẫu khi tải) | ~10 GB là chấp nhận được; linh hoạt khi đổi tỉ lệ lấy mẫu hoặc chạy video liên tục cho đếm xe |
| 2026-11-22 | Data/checkpoint/output để **trong repo**, loại khỏi git bằng `.gitignore` | Không có thư mục người dùng trên `/mnt/extra_storage`; `/home` không có quota riêng |
| 2026-11-22 | EDA tính trên **toàn bộ nhãn XML**; việc lấy mẫu frame chỉ áp dụng cho tập train | Thống kê phản ánh đúng dataset; báo cáo so sánh phân bố trước/sau lấy mẫu |

## Quyết định còn mở (cần người dùng chốt, nên dựa trên EDA)

- Giữ 4 lớp (`car`, `bus`, `van`, `others`) hay gộp lớp.
- Tỉ lệ lấy mẫu frame cho train (đề xuất ban đầu: 1/10) và frame nào dùng cho test.
- Tách tập validation từ 60 video train theo video (bao nhiêu video, theo quy tắc gì).
- Cách xử lý ignored region khi train (tô đen/bỏ loss) và khi đánh giá (bỏ dự đoán nằm trong vùng) — phải thống nhất cho cả 4 mô hình.
- Phiên bản 4 mô hình (đề xuất: Faster R-CNN R50-FPN, FCOS R50-FPN, Deformable DETR hoặc RT-DETR, YOLOv8/YOLO11) và framework (MMDetection + Ultralytics).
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

Cấu trúc XML (đã kiểm tra trên `MVI_20011.xml`):

- `<sequence name>` → `<sequence_attribute camera_state sence_weather>` (chú ý: `sence` là lỗi chính tả gốc).
- `<ignored_region>` → nhiều `<box left top width height>`: vùng có xe nhưng không gán nhãn.
- `<frame num density>` → `<target_list>` → `<target id>`:
  - `<box left top width height>` (pixel, góc trên trái + kích thước),
  - `<attribute orientation speed trajectory_length truncation_ratio vehicle_type>`,
  - `<occlusion>` → `<region_overlap ...>` (chỉ có khi xe bị che khuất).

## Kế hoạch các bước

1. ✅ Chọn và tải dataset.
2. ⏳ Hiểu data:
   - 2.1 Tạo môi trường `uv` (numpy, pandas, matplotlib, opencv, lxml — chưa cần PyTorch);
     viết script parse XML và vẽ box/ignored region/xe bị che khuất lên ~10–20 frame
     từ các video và điều kiện khác nhau; kiểm tra toạ độ khớp với xe.
   - 2.2 EDA trên toàn bộ nhãn: số frame/box/xe theo split, theo lớp, kích thước
     (small/medium/large theo COCO), mức che khuất, truncation, thời tiết, mật độ;
     xuất bảng/hình và ghi vào `docs/dataset.md`.
   - 2.3 Đề xuất quy tắc dữ liệu (các mục "Quyết định còn mở" về data) kèm số liệu; người dùng chốt.
3. Chuyển định dạng sang COCO JSON + YOLO TXT bằng cùng một script/quy tắc; chạy thử YOLO end-to-end.
4. Train đủ 4 baseline theo protocol chung.
5. Phân tích lỗi xe nhỏ/che khuất → cải tiến → ablation.
6. Tracking/đếm xe và (nếu chốt) mô phỏng điều khiển đèn.
7. Viết báo cáo.

## Nhật ký

### 2026-11-22
- Chọn UA-DETRAC; viết `scripts/download_ua_detrac.sh`; tải đủ ảnh + nhãn XML train/test,
  kiểm tra zip không lỗi, giải nén, xoá zip.
- Tạo `.gitignore` (data/, runs/, outputs/, weights, .venv/) và thư mục `docs/`, `scripts/`.
- Cập nhật `AGENTS.md` mục 3–5 theo trạng thái mới.
- Commit `06c2777` và push lên `origin/main`. Git trên lab2 đã có user.name/email;
  push qua HTTPS dùng tài khoản GitHub đăng nhập trong VS Code (chưa có SSH key).
