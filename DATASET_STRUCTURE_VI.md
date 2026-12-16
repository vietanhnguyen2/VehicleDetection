# Hướng dẫn cấu trúc và đọc dataset UA-DETRAC tại workspace

Tài liệu được tạo ngày 2026-12-03 bằng cách kiểm tra trực tiếp thư mục này, phân tích toàn bộ 100 XML và đối chiếu tên ảnh. Các thống kê dưới đây mô tả bản dữ liệu cục bộ, không suy ra từ thông số trên Internet.

## 1. Thư mục gốc và cấu trúc

```text
/home/intern/.cache/kagglehub/datasets/bratjay/ua-detrac-orig/versions/2/
├── DETRAC-Images/
│   └── DETRAC-Images/
│       ├── MVI_20011/
│       │   ├── img00001.jpg
│       │   ├── img00002.jpg
│       │   └── ...
│       └── ...                           # tổng 100 sequence
├── DETRAC-Train-Annotations-XML/
│   └── DETRAC-Train-Annotations-XML/
│       ├── MVI_20011.xml
│       └── ...                           # 60 XML
├── DETRAC-Test-Annotations-XML/
│   └── DETRAC-Test-Annotations-XML/
│       └── ...                           # 40 XML
└── DETRAC-MOT-toolkit/
    └── DETRAC-MOT-toolkit/
        ├── README.md
        ├── DETRAC_experiment.m
        ├── initialize_environment.m
        ├── run_experiment.m
        ├── sequences.txt
        ├── thresh.txt
        ├── utils/
        ├── evaluation/
        └── trackers/
```

**Lưu ý đường dẫn:** mỗi thư mục chính có một lớp con trùng tên. Ảnh train và test nằm chung; lấy danh sách sequence theo thư mục XML tương ứng, không suy đoán split từ tiền tố `MVI_`.

## 2. Thống kê thực tế

| Tập | Sequence/XML | Ảnh JPG | Frame có trong XML | Box đối tượng | ID phân biệt cộng theo sequence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 60 | 83,791 | 82,085 | 598,281 | 5,952 |
| Test | 40 | 56,340 | 56,167 | 675,774 | 2,337 |
| Tổng | 100 | 140,131 | 138,252 | 1,274,055 | 8,289 |

- JPG chiếm 9.842.424.283 byte (~9,17 GiB); 100 XML chiếm 406.284.262 byte (~387,46 MiB).
- Đọc header ảnh đầu tiên của từng sequence: cả 100 ảnh mẫu đều RGB, kích thước **960 × 540** (rộng × cao). Chưa giải mã/kiểm tra toàn bộ JPG; loader nên đọc kích thước ảnh thực tế.
- 407 box vùng bỏ qua (`ignored_region`): 244 train, 163 test.
- Không thấy frame XML có danh sách target rỗng; `density` khớp số target trong toàn bộ frame XML đã đọc.
- Thời tiết tính theo sequence: cloudy 30, night 28, sunny 23, rainy 19. Camera: stable 53, unstable 47.

Số box theo nhãn, cộng cả hai tập (mỗi lần một phương tiện xuất hiện trong một frame được tính một box):

| Nhãn XML | Số box |
| --- | ---: |
| `car` | 1,052,408 |
| `van` | 95,570 |
| `others` | 20,641 |
| `bus` | 105,436 |

## 3. Quan hệ sequence → XML → ảnh

```text
Train XML: DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML/MVI_20011.xml
Sequence:  <sequence name="MVI_20011">
Frame:     <frame density="7" num="1">
Ảnh:       DETRAC-Images/DETRAC-Images/MVI_20011/img00001.jpg
```

Công thức tên ảnh: `f"img{frame_num:05d}.jpg"`. Dùng `frame.attrib["num"]`, không dùng chỉ số vòng lặp. ID frame bắt đầu từ 1 trong quy ước tên này; chỉ số mảng Python thường bắt đầu từ 0. Sắp xếp tên ảnh hoặc frame khi cần thứ tự thời gian; không dựa vào thứ tự `os.listdir()`.

`target id` dùng để liên kết phương tiện qua các frame trong cùng sequence. Khi gộp dữ liệu, khóa track phải là `(sequence_name, target_id)`, vì ID có thể lặp giữa các sequence.

### Ảnh không có frame XML

Có **1.879 ảnh** không có phần tử frame tương ứng trong XML, thuộc 18 sequence dưới đây. Không có frame XML nào thiếu ảnh tương ứng. Chưa xác định lý do ảnh không có nhãn: **không tự động coi chúng là ảnh nền không có đối tượng**. Với supervised learning, có thể bắt đầu bằng các frame thực sự được ghi trong XML; với tracking, giữ nguyên số frame gốc, không đánh lại số liên tiếp.

| Sequence | Ảnh không có frame XML |
| --- | ---: |
| MVI_39761 | 337 |
| MVI_39781 | 4 |
| MVI_39811 | 570 |
| MVI_39851 | 134 |
| MVI_39931 | 188 |
| MVI_40152 | 4 |
| MVI_40162 | 39 |
| MVI_40211 | 27 |
| MVI_40213 | 8 |
| MVI_40991 | 153 |
| MVI_40992 | 38 |
| MVI_63544 | 204 |
| MVI_39051 | 69 |
| MVI_39211 | 94 |
| MVI_39271 | 4 |
| MVI_40743 | 1 |
| MVI_40763 | 4 |
| MVI_40793 | 1 |

## 4. Schema XML

Ví dụ rút gọn từ `MVI_20011.xml`:

```xml
<sequence name="MVI_20011">
  <sequence_attribute camera_state="unstable" sence_weather="sunny"/>
  <ignored_region>
    <box left="778.75" top="24.75" width="181.75" height="63.5"/>
  </ignored_region>
  <frame density="7" num="1">
    <target_list>
      <target id="1">
        <box left="592.75" top="378.8" width="160.05" height="162.2"/>
        <attribute orientation="18.488" speed="6.859"
          trajectory_length="5" truncation_ratio="0.1" vehicle_type="car"/>
      </target>
    </target_list>
  </frame>
</sequence>
```

Ví dụ trên lược bớt 6 target và các vùng bỏ qua khác; giá trị `density="7"` giữ theo bản gốc.

| Cấp / trường | Kiểu nên đọc | Ý nghĩa / cách dùng |
| --- | --- | --- |
| `sequence.name` | str | Tên sequence, khớp thư mục ảnh và tên XML |
| `sequence_attribute.camera_state` | str | `stable` hoặc `unstable` |
| `sequence_attribute.sence_weather` | str | `sunny`, `cloudy`, `rainy`, `night`; **giữ đúng lỗi chính tả `sence_weather`** |
| `ignored_region/box` | danh sách box float | Vùng bỏ qua cấp sequence, áp dụng cho các frame; không phải nhãn phương tiện |
| `frame.num` | int | Số frame gốc để tìm ảnh |
| `frame.density` | int | Số target được ghi trong frame |
| `target.id` | int | ID track trong sequence |
| `target/box` | float × 4 | `left`, `top`, `width`, `height`, theo tọa độ ảnh |
| `attribute.vehicle_type` | str | Nhãn loại phương tiện |
| `attribute.truncation_ratio` | float | Tỷ lệ cắt cụt được cung cấp trong nhãn |
| `attribute.orientation` | float | Hướng được cung cấp; phần mã đã kiểm tra không xác định đầy đủ quy ước trục/đơn vị |
| `attribute.speed` | float | Giá trị speed gốc; không tự coi là km/h hoặc m/s |
| `attribute.trajectory_length` | int | Độ dài quỹ đạo ghi trong XML; giữ nguyên khi nhập dữ liệu |
| `target/occlusion/region_overlap` | danh sách | Vùng chồng lấp tùy chọn; một target có thể có nhiều vùng |
| `region_overlap.left/top/width/height` | float | Box của vùng chồng lấp |
| `region_overlap.occlusion_id` | int | Mã liên quan tới occlusion; lưu nguyên, chưa suy diễn thành ID che khuất nếu chưa kiểm chứng |
| `region_overlap.occlusion_status` | int | Quan sát thấy `-1`, `0`, `1`; mã đã đọc không giải thích đầy đủ ý nghĩa từng giá trị |

XML lưu tất cả thuộc tính dạng chuỗi, cần ép kiểu rõ ràng. `occlusion` có thể không tồn tại; `ignored_region` có thể không có box. Không nhầm `truncation_ratio` với tỷ lệ occlusion.

### Box và chuyển định dạng

Box gốc là **XYWH**, số thực, chưa chuẩn hóa:

```python
x1, y1 = left, top
x2, y2 = left + width, top + height
# YOLO, sau khi lựa chọn chính sách clip và biết kích thước ảnh W, H:
cx = (x1 + x2) / (2 * W)
cy = (y1 + y2) / (2 * H)
w = (x2 - x1) / W
h = (y2 - y1) / H
```

Không thêm `+1` vào công thức khi chưa có yêu cầu định dạng cụ thể. Giữ float trong xử lý; chỉ làm tròn khi vẽ/cắt ảnh. Tài liệu/mã cục bộ đã đọc chưa đủ để khẳng định toàn bộ quy ước gốc 0 hay 1 của tọa độ, nên không tự trừ 1 khi nhập.

Kiểm tra với biên 960 × 540 cho thấy **130.181 box target** có ít nhất một cạnh vượt biên; một số box chỉ vượt sát biên. Không thấy box target có width/height ≤ 0. Nếu mô hình yêu cầu box nằm trong ảnh, clip XYXY theo kích thước thực tế rồi loại box có diện tích bằng 0; lưu bản gốc để đối chiếu. Khi resize/crop/flip, biến đổi đồng thời box, vùng bỏ qua và vùng occlusion nếu có sử dụng.

### Mã lớp

`utils/struct2gt.m` có ánh xạ: `car=1`, `bus=2`, `truck=3`, `van=4`, `others=5`. Bản XML hiện tại **không có target nhãn `truck`**. Với mô hình mới có thể chọn ánh xạ 0-based như `car=0, bus=1, van=2, others=3`; đây là lựa chọn triển khai, phải lưu mapping và dùng nhất quán. Không dùng trực tiếp mã lớp MATLAB làm chỉ số lớp mà không kiểm tra yêu cầu framework.

## 5. Bộ đọc Python tham khảo

Chỉ dùng thư viện chuẩn cho phần XML. Hàm sinh từng frame, giữ nguyên metadata, box gốc và các vùng occlusion; không tự gán nhãn cho ảnh thiếu frame XML.

```python
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path("/home/intern/.cache/kagglehub/datasets/bratjay/ua-detrac-orig/versions/2")
IMAGE_ROOT = ROOT / "DETRAC-Images" / "DETRAC-Images"

def read_box(node):
    return [float(node.attrib[k]) for k in ("left", "top", "width", "height")]

def iter_sequence(xml_path):
    root = ET.parse(xml_path).getroot()
    sequence = root.attrib["name"]
    metadata_node = root.find("sequence_attribute")
    metadata = dict(metadata_node.attrib) if metadata_node is not None else {}
    ignored = [read_box(b) for b in root.findall("ignored_region/box")]
    frames = sorted(root.findall("frame"), key=lambda f: int(f.attrib["num"]))
    for frame in frames:
        frame_id = int(frame.attrib["num"])
        image_path = IMAGE_ROOT / sequence / f"img{frame_id:05d}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        targets = []
        for target in frame.findall("target_list/target"):
            a = target.find("attribute").attrib
            overlaps = []
            for region in target.findall("occlusion/region_overlap"):
                overlaps.append({
                    "bbox_xywh": read_box(region),
                    "occlusion_id": int(region.attrib["occlusion_id"]),
                    "occlusion_status": int(region.attrib["occlusion_status"]),
                })
            targets.append({
                "track_id": int(target.attrib["id"]),
                "bbox_xywh": read_box(target.find("box")),
                "label": a["vehicle_type"],
                "orientation": float(a["orientation"]),
                "speed": float(a["speed"]),
                "trajectory_length": int(a["trajectory_length"]),
                "truncation_ratio": float(a["truncation_ratio"]),
                "occlusions": overlaps,
            })
        yield {
            "sequence": sequence,
            "frame_id": frame_id,
            "image_path": image_path,
            "density": int(frame.attrib["density"]),
            "sequence_attributes": metadata,
            "ignored_regions_xywh": ignored,
            "targets": targets,
        }

def iter_split(split="train"):
    if split not in {"train", "test"}:
        raise ValueError("split phải là train hoặc test")
    folder = f"DETRAC-{split.title()}-Annotations-XML"
    for xml_path in sorted((ROOT / folder / folder).glob("*.xml")):
        yield from iter_sequence(xml_path)

sample = next(iter_split("train"))
print(sample["image_path"], sample["frame_id"], len(sample["targets"]))
# MVI_20011/img00001.jpg, 1, 7
# Đọc ảnh khi cần: PIL.Image.open(sample["image_path"]).convert("RGB")
```

Mỗi lần gọi `iter_sequence` parse một XML, không nạp toàn bộ dataset hay ảnh vào RAM. Với PyTorch, nên tạo index `(xml/sequence, frame_id, image_path, annotation)` một lần hoặc cache nhãn theo sequence; tránh parse lại XML trong mỗi `__getitem__`. Nếu cần tiết kiệm thêm RAM, dùng `ElementTree.iterparse` và clear phần tử sau khi xử lý, đồng thời giữ metadata cấp sequence.

## 6. Bắt đầu xử lý và huấn luyện

1. Dùng danh sách XML để xác định split và ghép đường dẫn ảnh theo `sequence.name` + `frame.num`.
2. Tạo validation bằng cách chia **sequence** từ tập train; tránh chia ngẫu nhiên frame liên tiếp vì gây rò rỉ hình ảnh/quỹ đạo giữa train và validation. Giữ tập test cho đánh giá cuối.
3. Chốt mapping lớp, chính sách clip box, xử lý vùng bỏ qua, truncation và occlusion; ghi cấu hình để tái lập.
4. Với detection, một sample thường gồm ảnh RGB, `boxes` XYXY float, `labels` int; giữ `track_id` nếu có thể cần tracking sau này. OpenCV đọc BGR nên đổi màu nếu mô hình yêu cầu RGB.
5. Với tracking, đọc theo sequence và thứ tự frame gốc; không nối track giữa hai sequence và không đánh lại số frame khi có khoảng trống nhãn.
6. Vẽ thử nhãn của vài frame ở nhiều sequence/thời tiết để xác nhận tọa độ trước khi huấn luyện.
7. Dữ liệu cục bộ không có timestamp/FPS trong schema XML đã kiểm tra. Không chuyển chênh lệch frame thành giây nếu chưa xác minh FPS từ nguồn phù hợp.

`ignored_region` ảnh hưởng cả huấn luyện và đánh giá. Không tự biến vùng bỏ qua thành background hay xóa box theo một ngưỡng tùy ý rồi coi đó là giao thức benchmark; nếu cần tái lập đánh giá DETRAC phải đọc thêm logic trong toolkit.

## 7. Toolkit đi kèm

Đây là mã MATLAB và các binary phục vụ đánh giá detection/tracking, không phải thư mục ảnh hoặc nhãn huấn luyện.

| Thành phần | Vai trò |
| --- | --- |
| `README.md` | Hướng dẫn gốc và thông tin trích dẫn |
| `DETRAC_experiment.m` | Điểm vào chạy thí nghiệm |
| `initialize_environment.m` | Đường dẫn ảnh/detection/annotation, split và tùy chọn đánh giá |
| `run_experiment.m` | Điều phối thí nghiệm |
| `utils/xml2struct.m`, `utils/struct2gt.m` | Đọc/chuyển XML và ánh xạ trường dữ liệu |
| `evaluation/seqs/` | Danh sách sequence cho các chế độ đánh giá |
| `evaluation/igrs/` | Dữ liệu vùng bỏ qua đi kèm toolkit |
| `evaluation/` | Mã metric, tiền xử lý và các executable đánh giá |
| `trackers/` | CEM, CMOT, DCT, FH2T, GOG, H2T, IHTLS, RMOT |

Cấu hình mặc định trỏ tới `./DETRAC-Images/`, `./DETRAC-Train-Detections/`, `./DETRAC-Train-Annotations-MAT/`; không khớp ngay với các đường dẫn lồng nhau của bản tải này. Không thấy thư mục detection dự đoán sẵn hoặc annotation MAT cấp dataset ở gốc. Có vài `.mat` bên trong toolkit, không nên nhầm là bộ annotation MAT đầy đủ.

README toolkit mô tả môi trường MATLAB cũ và chạy trên Windows; các `.exe`, `.dll`, `.mex*` không phải script Python có thể dùng trực tiếp. Không cần chạy toolkit để tự đọc ảnh/XML bằng Python. Phần comment nói test annotations không có sẵn phản ánh cấu hình lịch sử của toolkit; **bản cục bộ này có 40 XML test**.

## 8. Danh mục toàn bộ sequence

`Frame XML` là số phần tử frame thực có, không phải số frame cuối. `Track` là số ID khác nhau trong từng XML. Bảng này giúp lập manifest và kiểm tra độ đầy đủ khi viết loader.

| Split | Sequence | Ảnh | Frame XML | Box target | Track | Vùng bỏ qua | Thời tiết | Camera |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Train | MVI_20011 | 664 | 664 | 7655 | 53 | 7 | sunny | unstable |
| Train | MVI_20012 | 936 | 936 | 8608 | 41 | 6 | sunny | unstable |
| Train | MVI_20032 | 437 | 437 | 1657 | 9 | 5 | sunny | unstable |
| Train | MVI_20033 | 784 | 784 | 5274 | 25 | 5 | sunny | unstable |
| Train | MVI_20034 | 800 | 800 | 9934 | 47 | 5 | sunny | unstable |
| Train | MVI_20035 | 800 | 800 | 11855 | 65 | 7 | sunny | unstable |
| Train | MVI_20051 | 906 | 906 | 8934 | 51 | 5 | sunny | unstable |
| Train | MVI_20052 | 694 | 694 | 8359 | 43 | 6 | sunny | unstable |
| Train | MVI_20061 | 800 | 800 | 9256 | 48 | 6 | sunny | unstable |
| Train | MVI_20062 | 800 | 800 | 4462 | 27 | 6 | sunny | unstable |
| Train | MVI_20063 | 800 | 800 | 6392 | 29 | 6 | sunny | unstable |
| Train | MVI_20064 | 800 | 800 | 14184 | 50 | 9 | sunny | unstable |
| Train | MVI_20065 | 1200 | 1200 | 17156 | 77 | 6 | sunny | unstable |
| Train | MVI_39761 | 1660 | 1323 | 3718 | 34 | 6 | night | stable |
| Train | MVI_39771 | 570 | 570 | 3605 | 27 | 5 | night | stable |
| Train | MVI_39781 | 1865 | 1861 | 7647 | 50 | 5 | night | stable |
| Train | MVI_39801 | 885 | 885 | 4853 | 43 | 7 | night | unstable |
| Train | MVI_39811 | 1070 | 500 | 599 | 9 | 5 | night | unstable |
| Train | MVI_39821 | 880 | 880 | 4195 | 34 | 10 | night | unstable |
| Train | MVI_39851 | 1420 | 1286 | 5126 | 37 | 4 | night | unstable |
| Train | MVI_39861 | 745 | 745 | 2394 | 14 | 4 | night | unstable |
| Train | MVI_39931 | 1270 | 1082 | 3931 | 27 | 2 | cloudy | unstable |
| Train | MVI_40131 | 1645 | 1645 | 15324 | 67 | 6 | cloudy | unstable |
| Train | MVI_40141 | 1600 | 1600 | 6222 | 33 | 7 | cloudy | stable |
| Train | MVI_40152 | 1750 | 1746 | 5612 | 49 | 6 | cloudy | unstable |
| Train | MVI_40161 | 1490 | 1490 | 6625 | 65 | 5 | cloudy | unstable |
| Train | MVI_40162 | 1765 | 1726 | 11261 | 89 | 8 | cloudy | unstable |
| Train | MVI_40171 | 1150 | 1150 | 8928 | 44 | 1 | cloudy | unstable |
| Train | MVI_40172 | 2635 | 2635 | 18142 | 102 | 3 | cloudy | unstable |
| Train | MVI_40181 | 1700 | 1700 | 7124 | 86 | 0 | cloudy | stable |
| Train | MVI_40191 | 2495 | 2495 | 38401 | 340 | 3 | cloudy | unstable |
| Train | MVI_40192 | 2195 | 2195 | 28183 | 313 | 3 | cloudy | unstable |
| Train | MVI_40201 | 925 | 925 | 10925 | 127 | 3 | cloudy | stable |
| Train | MVI_40204 | 1225 | 1225 | 22428 | 179 | 2 | cloudy | stable |
| Train | MVI_40211 | 1950 | 1923 | 6892 | 215 | 0 | cloudy | unstable |
| Train | MVI_40212 | 1690 | 1690 | 7879 | 214 | 0 | cloudy | unstable |
| Train | MVI_40213 | 1790 | 1782 | 7702 | 231 | 0 | cloudy | unstable |
| Train | MVI_40241 | 2320 | 2320 | 21347 | 338 | 2 | cloudy | stable |
| Train | MVI_40243 | 1265 | 1265 | 10548 | 173 | 3 | cloudy | stable |
| Train | MVI_40244 | 1345 | 1345 | 8811 | 162 | 4 | cloudy | stable |
| Train | MVI_40732 | 2120 | 2120 | 11512 | 72 | 0 | night | stable |
| Train | MVI_40751 | 1145 | 1145 | 7386 | 41 | 1 | night | stable |
| Train | MVI_40752 | 2025 | 2025 | 16852 | 193 | 5 | night | stable |
| Train | MVI_40871 | 1720 | 1720 | 36625 | 37 | 5 | rainy | unstable |
| Train | MVI_40962 | 1875 | 1875 | 7580 | 90 | 5 | night | stable |
| Train | MVI_40963 | 1820 | 1820 | 11639 | 144 | 2 | night | stable |
| Train | MVI_40981 | 1995 | 1995 | 10349 | 121 | 2 | night | stable |
| Train | MVI_40991 | 1820 | 1667 | 4482 | 28 | 3 | night | unstable |
| Train | MVI_40992 | 2160 | 2122 | 5062 | 45 | 3 | night | stable |
| Train | MVI_41063 | 1505 | 1505 | 10048 | 167 | 3 | sunny | stable |
| Train | MVI_41073 | 1825 | 1825 | 10295 | 175 | 3 | sunny | stable |
| Train | MVI_63521 | 2055 | 2055 | 15088 | 90 | 2 | rainy | stable |
| Train | MVI_63525 | 985 | 985 | 3470 | 32 | 2 | rainy | stable |
| Train | MVI_63544 | 1160 | 956 | 1963 | 17 | 9 | rainy | stable |
| Train | MVI_63552 | 1150 | 1150 | 7113 | 152 | 3 | rainy | unstable |
| Train | MVI_63553 | 1405 | 1405 | 10775 | 190 | 2 | rainy | unstable |
| Train | MVI_63554 | 1445 | 1445 | 9847 | 188 | 1 | rainy | unstable |
| Train | MVI_63561 | 1285 | 1285 | 9803 | 188 | 3 | rainy | unstable |
| Train | MVI_63562 | 1185 | 1185 | 6680 | 138 | 4 | rainy | unstable |
| Train | MVI_63563 | 1390 | 1390 | 9564 | 177 | 3 | rainy | unstable |
| Test | MVI_39031 | 1470 | 1470 | 10354 | 46 | 3 | sunny | unstable |
| Test | MVI_39051 | 1120 | 1051 | 2443 | 30 | 2 | sunny | stable |
| Test | MVI_39211 | 1660 | 1566 | 4329 | 21 | 1 | sunny | stable |
| Test | MVI_39271 | 1570 | 1566 | 8502 | 47 | 4 | sunny | stable |
| Test | MVI_39311 | 1505 | 1505 | 22457 | 51 | 7 | sunny | unstable |
| Test | MVI_39361 | 2030 | 2030 | 12108 | 72 | 6 | sunny | unstable |
| Test | MVI_39371 | 1390 | 1390 | 6491 | 65 | 2 | sunny | stable |
| Test | MVI_39401 | 1385 | 1385 | 14097 | 129 | 4 | sunny | unstable |
| Test | MVI_39501 | 540 | 540 | 5778 | 28 | 10 | cloudy | stable |
| Test | MVI_39511 | 380 | 380 | 2367 | 13 | 8 | cloudy | stable |
| Test | MVI_40701 | 1130 | 1130 | 15879 | 63 | 2 | cloudy | stable |
| Test | MVI_40711 | 1030 | 1030 | 7829 | 53 | 3 | cloudy | stable |
| Test | MVI_40712 | 2400 | 2400 | 23627 | 69 | 5 | cloudy | stable |
| Test | MVI_40714 | 1180 | 1180 | 33935 | 62 | 3 | cloudy | stable |
| Test | MVI_40742 | 1655 | 1655 | 25140 | 33 | 5 | night | stable |
| Test | MVI_40743 | 1630 | 1629 | 13773 | 72 | 6 | night | stable |
| Test | MVI_40761 | 2030 | 2030 | 20981 | 73 | 2 | night | unstable |
| Test | MVI_40762 | 1825 | 1825 | 14992 | 64 | 2 | night | unstable |
| Test | MVI_40763 | 1745 | 1741 | 9942 | 57 | 2 | night | unstable |
| Test | MVI_40771 | 1720 | 1720 | 11120 | 72 | 5 | night | unstable |
| Test | MVI_40772 | 1200 | 1200 | 15514 | 61 | 2 | night | stable |
| Test | MVI_40773 | 985 | 985 | 7909 | 29 | 5 | night | stable |
| Test | MVI_40774 | 950 | 950 | 5783 | 17 | 4 | night | stable |
| Test | MVI_40775 | 975 | 975 | 11165 | 55 | 6 | night | stable |
| Test | MVI_40792 | 1810 | 1810 | 12088 | 38 | 4 | night | stable |
| Test | MVI_40793 | 1960 | 1959 | 18788 | 87 | 3 | night | stable |
| Test | MVI_40851 | 1140 | 1140 | 15270 | 42 | 2 | cloudy | stable |
| Test | MVI_40852 | 1150 | 1150 | 20791 | 67 | 2 | cloudy | stable |
| Test | MVI_40853 | 1590 | 1590 | 33701 | 72 | 2 | cloudy | stable |
| Test | MVI_40854 | 1195 | 1195 | 20099 | 87 | 3 | cloudy | stable |
| Test | MVI_40855 | 1090 | 1090 | 30093 | 55 | 3 | cloudy | stable |
| Test | MVI_40863 | 1670 | 1670 | 32703 | 30 | 5 | rainy | stable |
| Test | MVI_40864 | 1515 | 1515 | 44689 | 81 | 3 | rainy | stable |
| Test | MVI_40891 | 1545 | 1545 | 28142 | 68 | 3 | rainy | stable |
| Test | MVI_40892 | 1790 | 1790 | 36840 | 135 | 3 | rainy | stable |
| Test | MVI_40901 | 1335 | 1335 | 11782 | 52 | 5 | rainy | stable |
| Test | MVI_40902 | 1005 | 1005 | 9608 | 85 | 6 | rainy | stable |
| Test | MVI_40903 | 1060 | 1060 | 22364 | 75 | 5 | rainy | unstable |
| Test | MVI_40904 | 1270 | 1270 | 12449 | 33 | 8 | rainy | stable |
| Test | MVI_40905 | 1710 | 1710 | 19852 | 48 | 7 | rainy | stable |

## 9. Phạm vi kiểm tra

Đã duyệt tên/tổng kích thước tệp, parse toàn bộ XML, thống kê target/ID/nhãn/vùng bỏ qua, đối chiếu tập tên ảnh cho mọi sequence và đọc header một ảnh mỗi sequence. Chưa giải mã toàn bộ ảnh để tìm JPG lỗi, chưa chạy toolkit hoặc xác minh ý nghĩa vật lý của các thuộc tính motion/occlusion. Các hướng dẫn trên phân biệt dữ liệu quan sát được với lựa chọn triển khai để tránh gán thêm giả định cho nhãn.
