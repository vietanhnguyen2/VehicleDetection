# Benchmark các mô hình đã train (mAP, tham số, thời gian suy luận)

Một lệnh/notebook dùng chung cho mọi kiến trúc đã đăng ký trong `src/detectors`.
Mỗi run được đánh giá trên **cùng split, cùng GPU, batch size 1**; mỗi ảnh vừa được
chấm điểm vừa được đo giờ, nên mAP và latency đến từ cùng một lượt chạy.

| Nhóm | Chỉ số | Ghi chú |
| --- | --- | --- |
| Độ chính xác | mAP@0.5, mAP@[.5:.95], mAP@0.75, AP_small, toàn bộ subgroup D4–D5 | `DetectionEvaluator` như lúc train, `score_thresh` của config (0.05) |
| Kích thước | Tổng tham số, GFLOPs/ảnh | GFLOPs từ `torch.utils.flop_counter` (2 FLOP/phép nhân-cộng, không tính NMS) |
| Tốc độ | Thời gian trung bình/ảnh, std, p50/p90/p95/p99, FPS | Đo `model.predict` (normalize + forward + decode/NMS), ảnh đã ở trên GPU, có `cuda.synchronize`; không tính đọc/giải mã JPEG |
| Bộ nhớ | Peak VRAM allocated/reserved | Reset trước mỗi mô hình |

## VRAM (Kaggle T4/P100 16 GB)

- Mỗi lần chỉ nạp **một** mô hình; xong thì `del` + `gc.collect()` + `torch.cuda.empty_cache()` trước mô hình kế tiếp.
- Batch size 1, `torch.inference_mode()`, fp32 mặc định (`--amp` để đo fp16 autocast, ghi ở cột precision).
- Lỗi out-of-memory hoặc lỗi bất kỳ của một mô hình được ghi `status=oom|error` trong `runs/<name>.json`;
  các mô hình còn lại vẫn chạy. Kết quả từng run được ghi ngay khi xong, `--skip-existing` chạy tiếp sau khi restart.

## Đầu vào

Mỗi run cần đúng cấu trúc output của trainer (zip từ notebook train giải nén là đủ):

```text
<thư mục bất kỳ>/outputs/<exp>/resolved_config.json
<thư mục bất kỳ>/outputs/<exp>/checkpoints/best_weights.pth   (fallback: final_weights.pth)
```

Tên run lấy từ `experiment_id` trong `resolved_config.json`; dataset (UA-DETRAC/SOICT) cũng lấy từ đó.
Mô hình mới (Faster R-CNN, DETR, YOLO, …) chỉ cần được đăng ký trong `src/detectors` và lưu output như trên.

## Chạy trên Kaggle

1. Build notebook: `uv run python scripts/build_kaggle_benchmark_notebook.py` → `notebooks/benchmark_models_kaggle.ipynb`.
2. Upload notebook; **Input**: dataset UA-DETRAC (`bratjay/ua-detrac-orig`), SOICT, và các zip kết quả train.
3. **Accelerator**: GPU. Chạy **Run All**. Ô "Danh sách run" in các run tìm được trước khi đo.
4. Kết quả ở `/kaggle/working/model_benchmark/`: `summary.md`, `summary.csv`, `summary.json`, `runs/<name>.json`
   (thêm latency từng ảnh để vẽ phân bố).

Thiết lập trong `SETTINGS`: `test_stride` (UA-DETRAC mặc định 10 ≈ 5,6k ảnh test, giống eval cuối notebook train;
đặt 1 cho holdout đầy đủ 56k ảnh), `only` để lọc run, `max_images` để chạy thử nhanh.

## Chạy bằng CLI

```bash
uv run python -m src.cli.compare --runs-root /path/to/runs \
    --data-root ua_detrac=/path/to/ua-detrac-orig --data-root soict=/path/to/soict \
    --split-config configs/ua_detrac_split.json --test-stride ua_detrac=10 \
    --output-dir outputs/model_benchmark
```

`--list` chỉ in danh sách run; `--run CONFIG WEIGHTS` chỉ định run thủ công.

## Giới hạn khi diễn giải

- Latency phụ thuộc GPU, driver, phiên bản torch: chỉ so sánh các dòng đo trong **cùng một lượt chạy/cùng GPU**.
  Hai GPU T4 của Kaggle có thể chênh nhau; notebook dùng `cuda:0`.
- Thời gian không gồm đọc ảnh và copy host→device; latency toàn pipeline sẽ cao hơn.
- Một lượt chạy, một seed; chưa có độ phân tán giữa các lần train.
