"""Find hard small-object test frames and render side-by-side GT / Baseline / Improved panels.

Usage (compare Baseline vs Improved on SOICT v2 or UA-DETRAC):
    uv run python scripts/visualize_small_object_cases.py \
      --baseline-config outputs/exp02_fcos_soict_v2/resolved_config.json \
      --baseline-weights outputs/exp02_fcos_soict_v2/checkpoints/best_weights.pth \
      --improved-config outputs/exp02_fcos_p2_soict_v2/resolved_config.json \
      --improved-weights outputs/exp02_fcos_p2_soict_v2/checkpoints/best_weights.pth \
      --data-root SOICT_HACKATHON_DATA_ver2 --split test --top-k 6 \
      --output-dir outputs/small_object_cases

Also works in baseline-only mode (omit --improved-config / --improved-weights) to mine
the hardest frames with the most missed small ground-truth vehicles (area < 32^2 px^2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageDraw

from src.config import load_experiment_config
from src.data import build_dataloaders
from src.inference import DetectorPredictor
from src.ops.boxes import box_iou


def match_small_ground_truth(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    *,
    small_area_thresh: float = 32.0 * 32.0,
    iou_thresh: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return boolean masks (is_small [G], is_detected [G]) for ground-truth boxes."""
    num_gt = len(gt_boxes)
    if num_gt == 0:
        empty = torch.zeros((0,), dtype=torch.bool)
        return empty, empty

    areas = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_min(0) * (
        gt_boxes[:, 3] - gt_boxes[:, 1]
    ).clamp_min(0)
    is_small = areas < float(small_area_thresh)
    is_detected = torch.zeros((num_gt,), dtype=torch.bool)
    if len(pred_boxes) == 0:
        return is_small, is_detected

    ious = box_iou(gt_boxes.cpu(), pred_boxes.cpu())
    same_class = gt_labels.cpu()[:, None] == pred_labels.cpu()[None, :]
    ious = torch.where(same_class, ious, torch.zeros_like(ious))
    is_detected = ious.max(dim=1).values >= float(iou_thresh)
    return is_small, is_detected


def compute_focus_crop_box(
    boxes: torch.Tensor,
    image_size: tuple[int, int],
    *,
    crop_fraction: float = 0.35,
) -> tuple[int, int, int, int]:
    """Center a zoom crop around the given focus boxes (falls back to top-center band)."""
    width, height = image_size
    crop_w = max(64, int(round(width * crop_fraction)))
    crop_h = max(64, int(round(height * crop_fraction)))
    if len(boxes) > 0:
        cx = float(((boxes[:, 0] + boxes[:, 2]) * 0.5).median().item())
        cy = float(((boxes[:, 1] + boxes[:, 3]) * 0.5).median().item())
    else:
        cx, cy = width * 0.5, height * 0.3
    x0 = int(max(0, min(width - crop_w, round(cx - crop_w * 0.5))))
    y0 = int(max(0, min(height - crop_h, round(cy - crop_h * 0.5))))
    return (x0, y0, min(width, x0 + crop_w), min(height, y0 + crop_h))


def _draw_panel(
    base_img: Image.Image,
    *,
    title: str,
    gt_boxes: torch.Tensor,
    is_small: torch.Tensor,
    missed_mask: torch.Tensor | None = None,
    pred_boxes: torch.Tensor | None = None,
    pred_labels: torch.Tensor | None = None,
    pred_scores: torch.Tensor | None = None,
    class_names: Sequence[str] = (),
    crop_box: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    canvas = base_img.copy()
    draw = ImageDraw.Draw(canvas)
    if pred_boxes is not None and pred_labels is not None and pred_scores is not None:
        for box, lbl, score in zip(
            pred_boxes.tolist(), pred_labels.tolist(), pred_scores.tolist()
        ):
            draw.rectangle(box, outline="#00e676", width=2)
            name = class_names[lbl] if 0 <= lbl < len(class_names) else str(lbl)
            draw.text((box[0] + 2, max(0, box[1] - 12)), f"{name} {score:.2f}", fill="#00e676")
    else:
        # Ground-truth panel: highlight small GT boxes in orange, normal GT in cyan.
        for box, small in zip(gt_boxes.tolist(), is_small.tolist()):
            color = "#ff9100" if small else "#00b0ff"
            draw.rectangle(box, outline=color, width=2)

    if missed_mask is not None:
        for box, missed in zip(gt_boxes.tolist(), missed_mask.tolist()):
            if missed:
                draw.rectangle(box, outline="#ff1744", width=3)

    if crop_box is not None:
        draw.rectangle(crop_box, outline="#ffea00", width=2)

    # Add header strip + bottom zoomed crop strip.
    w, h = canvas.size
    header_h = 28
    zoom_h = int(round(h * 0.42))
    out = Image.new("RGB", (w, header_h + h + zoom_h), (24, 24, 28))
    header_draw = ImageDraw.Draw(out)
    header_draw.text((10, 7), title, fill="#ffffff")
    out.paste(canvas, (0, header_h))
    if crop_box is not None:
        cropped = canvas.crop(crop_box).resize((w, zoom_h), Image.Resampling.BILINEAR)
        out.paste(cropped, (0, header_h + h))
        header_draw.rectangle((0, header_h + h, w - 1, header_h + h + zoom_h - 1), outline="#ffea00", width=2)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", required=True, help="Baseline experiment YAML/JSON config")
    parser.add_argument("--baseline-weights", required=True, help="Baseline checkpoint (.pth)")
    parser.add_argument("--improved-config", default=None, help="Optional improved model config")
    parser.add_argument("--improved-weights", default=None, help="Optional improved checkpoint (.pth)")
    parser.add_argument("--data-root", default=None, help="Optional override for data.root")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="Split to scan")
    parser.add_argument("--score-thresh", type=float, default=0.30, help="Prediction confidence threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.50, help="IoU threshold for small-GT match")
    parser.add_argument("--small-area", type=float, default=1024.0, help="COCO small area threshold (32^2)")
    parser.add_argument("--max-images", type=int, default=0, help="Limit scanned images (0 = all)")
    parser.add_argument("--top-k", type=int, default=6, help="Number of hard-case panels to save")
    parser.add_argument("--device", default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--output-dir", default="outputs/small_object_cases", help="Output folder")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = [f"device={args.device}"]
    if args.data_root:
        overrides.append(f"data.root={json.dumps(args.data_root)}")

    base_cfg = load_experiment_config(args.baseline_config, overrides=overrides)
    loaders = build_dataloaders(base_cfg)
    loader = loaders.test if args.split == "test" else loaders.val
    if loader is None:
        raise ValueError(f"Split {args.split!r} is not available for dataset {base_cfg.data.dataset!r}")
    dataset = loader.dataset

    base_pred = DetectorPredictor.from_config(base_cfg, weights_path=args.baseline_weights, device=args.device)
    imp_pred = None
    if args.improved_config and args.improved_weights:
        imp_cfg = load_experiment_config(args.improved_config, overrides=overrides)
        imp_pred = DetectorPredictor.from_config(imp_cfg, weights_path=args.improved_weights, device=args.device)

    total = len(dataset) if args.max_images <= 0 else min(len(dataset), args.max_images)
    records: list[dict] = []
    for idx in range(total):
        _, target = dataset[idx]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        with Image.open(target["image_path"]) as img:
            pil_img = img.convert("RGB")
        _, b_out = base_pred.predict_image(pil_img, score_thresh=args.score_thresh)
        is_small, b_det = match_small_ground_truth(
            gt_boxes,
            gt_labels,
            b_out.boxes,
            b_out.labels,
            small_area_thresh=args.small_area,
            iou_thresh=args.iou_thresh,
        )
        small_total = int(is_small.sum().item())
        if small_total == 0:
            continue
        b_missed = is_small & ~b_det
        b_miss_count = int(b_missed.sum().item())

        recovered_count = 0
        i_miss_count = b_miss_count
        if imp_pred is not None:
            _, i_out = imp_pred.predict_image(pil_img, score_thresh=args.score_thresh)
            _, i_det = match_small_ground_truth(
                gt_boxes,
                gt_labels,
                i_out.boxes,
                i_out.labels,
                small_area_thresh=args.small_area,
                iou_thresh=args.iou_thresh,
            )
            recovered = b_missed & i_det
            recovered_count = int(recovered.sum().item())
            i_miss_count = int((is_small & ~i_det).sum().item())

        records.append({
            "index": idx,
            "video_id": str(target.get("video_id", "unknown")),
            "frame_num": int(target.get("frame_num", idx)),
            "image_path": str(target["image_path"]),
            "small_gt": small_total,
            "baseline_small_missed": b_miss_count,
            "improved_small_missed": i_miss_count,
            "small_recovered": recovered_count,
        })

    if imp_pred is not None:
        records.sort(key=lambda r: (r["small_recovered"], r["baseline_small_missed"], r["small_gt"]), reverse=True)
    else:
        records.sort(key=lambda r: (r["baseline_small_missed"], r["small_gt"]), reverse=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = records[: args.top_k]

    for rank, rec in enumerate(selected, start=1):
        _, target = dataset[rec["index"]]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        with Image.open(target["image_path"]) as img:
            pil_img = img.convert("RGB")
        _, b_out = base_pred.predict_image(pil_img, score_thresh=args.score_thresh)
        is_small, b_det = match_small_ground_truth(
            gt_boxes, gt_labels, b_out.boxes, b_out.labels,
            small_area_thresh=args.small_area, iou_thresh=args.iou_thresh,
        )
        b_missed = is_small & ~b_det

        focus_boxes = gt_boxes[b_missed] if b_missed.any() else gt_boxes[is_small]
        crop_box = compute_focus_crop_box(focus_boxes, pil_img.size)

        panels = [
            _draw_panel(
                pil_img,
                title=f"Ground Truth (orange=small GT: {rec['small_gt']})",
                gt_boxes=gt_boxes,
                is_small=is_small,
                crop_box=crop_box,
            ),
            _draw_panel(
                pil_img,
                title=f"Baseline (red=missed small: {rec['baseline_small_missed']}/{rec['small_gt']})",
                gt_boxes=gt_boxes,
                is_small=is_small,
                missed_mask=b_missed,
                pred_boxes=b_out.boxes,
                pred_labels=b_out.labels,
                pred_scores=b_out.scores,
                class_names=base_cfg.model.class_names,
                crop_box=crop_box,
            ),
        ]
        if imp_pred is not None:
            _, i_out = imp_pred.predict_image(pil_img, score_thresh=args.score_thresh)
            _, i_det = match_small_ground_truth(
                gt_boxes, gt_labels, i_out.boxes, i_out.labels,
                small_area_thresh=args.small_area, iou_thresh=args.iou_thresh,
            )
            i_missed = is_small & ~i_det
            panels.append(
                _draw_panel(
                    pil_img,
                    title=(
                        f"Improved (missed small: {rec['improved_small_missed']}/{rec['small_gt']}, "
                        f"+{rec['small_recovered']} recovered)"
                    ),
                    gt_boxes=gt_boxes,
                    is_small=is_small,
                    missed_mask=i_missed,
                    pred_boxes=i_out.boxes,
                    pred_labels=i_out.labels,
                    pred_scores=i_out.scores,
                    class_names=base_cfg.model.class_names,
                    crop_box=crop_box,
                )
            )

        pw, ph = panels[0].size
        gap = 8
        sheet = Image.new("RGB", (pw * len(panels) + gap * (len(panels) - 1), ph), (16, 16, 20))
        for i, panel in enumerate(panels):
            sheet.paste(panel, (i * (pw + gap), 0))
        fname = f"case_{rank:02d}_{rec['video_id']}_f{rec['frame_num']:05d}.png"
        sheet.save(out_dir / fname)
        rec["panel_file"] = fname

    (out_dir / "hard_cases_summary.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(selected)} hard-case small-object panels to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
