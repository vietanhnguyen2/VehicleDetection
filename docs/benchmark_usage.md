# Benchmark các mô hình đã train (mAP, tham số, thời gian suy luận)

Một lệnh/notebook dùng chung cho mọi kiến trúc đã đăng ký trong `src/detectors`.
Mỗi run được đánh giá trên **cùng split, cùng GPU, batch size 1**; mỗi ảnh vừa được
chấm điểm vừa được đo giờ, nên mAP và latency đến từ cùng một lượt chạy.

| Nhóm | Chỉ số | Ghi chú |
| --- | --- | --- |
| Độ chính xác | mAP@0.5, mAP@[.5:.95], mAP@0.75, AP_small, toàn bộ subgroup D4–D5 | `DetectionEvaluator` như lúc train; ngưỡng `evaluation.score_thresh` nếu config có (YOLO26m: 0.001), nếu không thì `model.score_thresh` (FCOS/RetinaNet: 0.05) |
| Kích thước | Tổng tham số, GFLOPs/ảnh | GFLOPs từ `torch.utils.flop_counter` (2 FLOP/phép nhân-cộng, không tính NMS) |
| Tốc độ | Thời gian trung bình/ảnh, std, p50/p90/p95/p99, FPS | Đo `model.predict` (normalize + forward + decode/NMS), ảnh đã ở trên GPU, có `cuda.synchronize`; không tính đọc/giải mã JPEG |
| Bộ nhớ | Peak VRAM allocated/reserved | Reset trước mỗi mô hình |

## VRAM (Kaggle T4/P100 16 GB)

- Mỗi lần chỉ nạp **một** mô hình; xong thì `del` + `gc.collect()` + `torch.cuda.empty_cache()` trước mô hình kế tiếp.
- Batch size 1, `torch.inference_mode()`, fp32 mặc định (`--amp` để đo fp16 autocast, ghi ở cột precision).
- `--devices cuda:0,cuda:1` chạy một tiến trình con cho mỗi GPU (`CUDA_VISIBLE_DEVICES` riêng), chia run xoay vòng theo
  từng dataset, rồi gộp `runs/*.json` thành một bảng. Mỗi GPU vẫn chỉ đo một model một lúc. Notebook Kaggle dùng
  `SETTINGS["devices"] = "auto"` (T4 ×2 → 2 tiến trình) và ghi module nhúng ra đĩa để tiến trình con import được `src`.
  `--run-name` lọc đúng tên run (khác `--only` là lọc theo chuỗi con).
- `--cudnn-benchmark` bật `torch.backends.cudnn.benchmark` (notebook Kaggle bật sẵn qua `SETTINGS["cudnn_benchmark"]`).
  Ảnh cùng kích thước (UA-DETRAC 540×960) thì warmup đã hấp thụ thời gian dò; dataset nhiều kích thước sẽ dò lại ở mỗi kích thước mới,
  làm tăng p99. Trạng thái ghi ở `hardware.cudnn_benchmark` và dòng Hardware của `summary.md`.
- Lỗi out-of-memory hoặc lỗi bất kỳ của một mô hình được ghi `status=oom|error` trong `runs/<name>.json`;
  các mô hình còn lại vẫn chạy. Kết quả từng run được ghi ngay khi xong, `--skip-existing` chạy tiếp sau khi restart.

## Đầu vào

Mỗi run cần đúng cấu trúc output của trainer (zip từ notebook train giải nén là đủ):

```text
<thư mục bất kỳ>/outputs/<exp>/resolved_config.json
<thư mục bất kỳ>/outputs/<exp>/checkpoints/best_weights.pth   (fallback: final_weights.pth)
```

Tên run lấy từ `experiment_id` trong `resolved_config.json`; dataset (UA-DETRAC/SOICT) cũng lấy từ đó.
Mô hình mới (DETR, …) chỉ cần được đăng ký trong `src/detectors` và lưu output như trên.

### Các run đầu vào (8 run = 4 kiến trúc × 2 dataset, 2026-12-14)

| `experiment_id` | Mô hình | Dataset | Nguồn | Dừng | Eval test cuối notebook train |
| --- | --- | --- | --- | --- | --- |
| `faster_rcnn_r50_fpn_imagenet_ua_detrac` | Faster R-CNN (local R50-FPN P2–P6) | UA-DETRAC | `vd-trained-models-v3.zip` | max_iterations 36000 (best val mAP 0.5379) | 5625 ảnh: mAP 0.4500, mAP@0.5 0.7194 |
| `faster_rcnn_r50_fpn_imagenet_soict` | Faster R-CNN (local R50-FPN P2–P6) | SOICT | `vd-trained-models-v3.zip` | max_iterations 24000 (best val mAP 0.5991) | 681 ảnh: mAP 0.5855, mAP@0.5 0.9041 |
| `exp02_fcos_r50_fpn` | FCOS | UA-DETRAC | `vd-trained-models-v3.zip` | | 5625 ảnh: mAP 0.4569, mAP@0.5 0.6852 |
| `exp02_fcos_r50_fpn_soict` | FCOS | SOICT | `vd-trained-models-v3.zip` | | 681 ảnh: mAP 0.5997, mAP@0.5 0.9183 |
| `exp05_retinanet_r50_fpn` | RetinaNet | UA-DETRAC | `vd-trained-models-v3.zip` | | 5625 ảnh: mAP 0.4415, mAP@0.5 0.6956 |
| `exp05_retinanet_r50_fpn_soict` | RetinaNet | SOICT | `vd-trained-models-v3.zip` | | 681 ảnh: mAP 0.5892, mAP@0.5 0.9135 |
| `yolo26m_ua_detrac_coco_backbone_musgd` | YOLO26m | UA-DETRAC | `vd-trained-models-v3.zip` | early stopping, bước 34000 (best val mAP 0.5371) | 5625 ảnh (stride 10): mAP 0.4028, mAP@0.5 0.5689 |
| `yolo26m_soict_coco_backbone_musgd` | YOLO26m | SOICT | `vd-trained-models-v3.zip` | max_iterations 24000 (best val mAP 0.6271) | 681 ảnh: mAP 0.6146, mAP@0.5 0.8983 |

Cột cuối lấy từ `eval_test_best.report.txt` / `*_test.report.txt` của người train (batch 4; `score_thresh` 0.05,
riêng YOLO26m 0.001). Đây chỉ là mốc để kiểm tra kết quả benchmark, không phải số liệu do notebook này đo.

- `vd-trained-models-v3.zip` (~1.09 GB, không commit, nằm ở `result/` của người dùng) gồm đủ 8 run,
  chỉ giữ `resolved_config.json`, `checkpoints/best_weights.pth` và file eval/history; upload làm **một** Kaggle dataset
  tên `models`. Hai run YOLO26m tải từ Drive nhóm (`UA_DETRAC/YOLO26m`, `SOICT/YOLO26m`), bỏ `last_checkpoint.pth`/`final_weights.pth`.
- Faster R-CNN là bản tự viết (`model.variant=resnet50_fpn_local`, `src/detectors/local/faster_rcnn.py`,
  `src/models/faster_rcnn/`). Hai run được train bằng code gốc của người phụ trách; PR #22 chuyển code đó vào
  convention của repo mà giữ nguyên khóa state_dict và hành vi, nên weight nạp strict vào bản hiện tại. Config gốc: `configs/experiments/faster_rcnn_r50_fpn_imagenet_{ua_detrac,soict}.yaml`.
- YOLO26m: `model.weights` trỏ tới `ghosteater1311/yolo26m-kaggle/.../yolo26m.pt` nhưng không cần file này hay `ultralytics`.
- Benchmark luôn ghi đè `pretrained=false`, `pretrained_backbone=false`: không tải ImageNet/COCO, mọi tham số lấy từ weight đã train.
- Config UA-DETRAC lưu `split_config` của dataset Kaggle người train; notebook luôn ghi đè bằng
  `configs/ua_detrac_split.json` nhúng sẵn.

## Chạy trên Kaggle

Lưu ý (2026-12-16): từ commit 9ed96bf, FCOS và RetinaNet dùng `torchvision.ops.batched_nms` như Faster R-CNN.
Latency FCOS/RetinaNet đo trước đó (lượt Kaggle 2026-12-14) dùng NMS cũ chạy trên CPU nên không so sánh được; cần chạy lại.


1. Build notebook: `uv run python scripts/build_kaggle_benchmark_notebook.py` → `notebooks/benchmark_models_kaggle.ipynb`.
2. Upload notebook; **Input**: dataset UA-DETRAC (`bratjay/ua-detrac-orig`), SOICT, và các zip kết quả train
   (dataset `models` = `vd-trained-models-v3.zip`). Ô "Danh sách run" phải in đủ **8** run.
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
