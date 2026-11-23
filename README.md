# VehicleDetection

## Khám phá dữ liệu UA-DETRAC

- [Tóm tắt dữ liệu và đề xuất tiền xử lý](docs/dataset.md)
- [Notebook EDA](notebooks/ua_detrac_eda.ipynb)

Từ thư mục gốc, chạy `uv sync --group eda` rồi mở notebook trong VS Code và
chọn kernel Python của `.venv/bin/python`. Chạy tất cả các cell để tạo bảng,
biểu đồ và xem ảnh gắn nhãn ngay trong notebook. Bản notebook trong Git để trống
output vì có ảnh từ dataset. Sau khi xem, dùng **Clear All Outputs** trước
khi lưu. Nếu dữ liệu nằm ngoài repo, đặt biến môi trường
`UA_DETRAC_ROOT` trỏ tới thư mục chứa ảnh và hai thư mục XML trước khi mở kernel.

Phần "Phân tích chi tiết" của notebook dùng bảng box/frame/video do
`scripts/ua_detrac_tables.py` tạo, cache dạng parquet ở `data/raw/eda_cache/`
(ngoài Git). Tạo lại cache: `.venv/bin/python -m scripts.ua_detrac_tables`.
Chạy toàn bộ notebook không cần mở VS Code:

```bash
uv run --group eda --with nbconvert jupyter nbconvert --to notebook --execute \
  notebooks/ua_detrac_eda.ipynb --output-dir /tmp/$USER --output eda_run.ipynb
```

Không chạy `jupyter nbconvert` trực tiếp: trên lab2 lệnh này gọi bản nbconvert
cũ ngoài `.venv` và lỗi khi khởi tạo matplotlib.
