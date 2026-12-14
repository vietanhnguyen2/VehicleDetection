"""Unified detection metrics supporting COCOeval, pure-PyTorch fallback, and research subgroups.

Computes:
  - Global COCO-style mAP@[.50:.95], mAP@0.50, mAP@0.75, mAR@100
  - Size-stratified AP on ORIGINAL image coordinates:
      * COCO thresholds (Decision D4 primary): small < 32^2, medium < 96^2, large >= 96^2
      * UA-DETRAC thresholds (Decision D4 secondary): sqrt(area) < 50, <= 150, > 150
  - Per-class AP@[.50:.95], AP@0.50 and GT counts
  - Optional UA-DETRAC Decision D5 occlusion subgroups (`none`, `partial`, `heavy`,
    plus source `vehicle` vs `background`) when targets include occlusion metadata
  - UA-DETRAC Decision D6 ignore-region filtering before matching
"""

from __future__ import annotations

import math
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from src.config.evaluation import DEFAULT_COCO_IOU_THRESHOLDS
from src.data.contracts import DetectionPrediction, TargetDict
from src.evaluation.ignore import filter_ignored_detections, mark_ignored_ground_truth

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    HAS_PYCOCOTOOLS = True
except ImportError:  # pragma: no cover - exercised when pycocotools is absent
    COCO = None  # type: ignore[assignment]
    COCOeval = None  # type: ignore[assignment]
    HAS_PYCOCOTOOLS = False


def _box_iou_matrix(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Compute pairwise IoU [N, M] between two xyxy box tensors."""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(
        min=0.0
    )
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(
        min=0.0
    )
    lt = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-9)
    return inter / union


def _compute_ap_coco101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated average precision."""
    if recalls.size == 0:
        return 0.0
    # Make precision monotonically non-increasing from right to left.
    mpre = precisions.copy()
    for idx in range(mpre.size - 2, -1, -1):
        if mpre[idx] < mpre[idx + 1]:
            mpre[idx] = mpre[idx + 1]
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, recall_thresholds, side="left")
    sampled = np.zeros_like(recall_thresholds)
    valid = inds < mpre.size
    sampled[valid] = mpre[inds[valid]]
    return float(sampled.mean())


def _score_records_ignore_aware(
    records: Sequence[dict[str, Any]],
    *,
    num_classes: int,
    class_names: Sequence[str],
    iou_thresholds: Sequence[float],
    max_detections: int,
    gt_filter_fn: Callable[[dict[str, Any]], Tensor] | None = None,
    pred_filter_fn: Callable[[dict[str, Any]], Tensor] | None = None,
) -> dict[str, Any]:
    """Compute ignore-aware COCO-101 AP/AR across classes and IoU thresholds.

    If `gt_filter_fn` is provided, GT boxes NOT matching the subgroup mask are
    treated as ignored (matching COCO's `areaRng` convention so detections on
    other sizes/subgroups are not falsely penalized as FP).
    """
    iou_thrs = [float(t) for t in iou_thresholds]
    num_thrs = len(iou_thrs)

    # Accumulate per (class, iou_thr): list of (score, is_tp) and total eligible GT.
    class_ap_by_thr = np.full((num_thrs, num_classes), -1.0, dtype=np.float64)
    class_ar_by_thr = np.full((num_thrs, num_classes), -1.0, dtype=np.float64)
    class_gt_counts = [0] * num_classes

    # Precompute subgroup masks once per record instead of repeating for every class.
    eff_ignored_per_rec = [
        (rec["gt_ignored"] | (~gt_filter_fn(rec))) if gt_filter_fn is not None else rec["gt_ignored"]
        for rec in records
    ]
    pred_in_sub_per_rec = [
        pred_filter_fn(rec) if pred_filter_fn is not None else None for rec in records
    ]

    for cls_id in range(num_classes):
        total_gt = 0
        per_rec_gt: list[tuple[Tensor, Tensor]] = []
        for rec, eff_ignored in zip(records, eff_ignored_per_rec):
            cls_gt_mask = rec["gt_labels"] == cls_id
            c_gt_boxes = rec["gt_boxes"][cls_gt_mask]
            c_gt_ignored = eff_ignored[cls_gt_mask]
            active_boxes = c_gt_boxes[~c_gt_ignored]
            ignored_boxes = c_gt_boxes[c_gt_ignored]
            total_gt += int(active_boxes.shape[0])
            per_rec_gt.append((active_boxes, ignored_boxes))

        class_gt_counts[cls_id] = total_gt
        if total_gt == 0:
            continue

        per_thr_scores: list[list[float]] = [[] for _ in range(num_thrs)]
        per_thr_tps: list[list[int]] = [[] for _ in range(num_thrs)]

        for rec, (active_boxes, ignored_boxes), pred_in_sub in zip(
            records, per_rec_gt, pred_in_sub_per_rec
        ):
            cls_pred_mask = rec["pred_labels"] == cls_id
            c_pred_scores = rec["pred_scores"][cls_pred_mask]
            if len(c_pred_scores) == 0:
                continue

            c_pred_boxes = rec["pred_boxes"][cls_pred_mask]
            c_pred_in_subgroup = (
                pred_in_sub[cls_pred_mask]
                if pred_in_sub is not None
                else torch.ones(len(c_pred_scores), dtype=torch.bool)
            )

            order = c_pred_scores.argsort(descending=True, stable=True)[:max_detections]
            c_pred_boxes = c_pred_boxes[order]
            c_pred_scores = c_pred_scores[order]
            c_pred_in_subgroup = c_pred_in_subgroup[order]

            num_active = int(active_boxes.shape[0])
            num_ignored = int(ignored_boxes.shape[0])

            # Fast path: no GT of this class in the image; every in-subgroup pred is FP.
            if num_active == 0 and num_ignored == 0:
                fp_scores = c_pred_scores[c_pred_in_subgroup].tolist()
                if fp_scores:
                    fp_zeros = [0] * len(fp_scores)
                    for t_idx in range(num_thrs):
                        per_thr_scores[t_idx].extend(fp_scores)
                        per_thr_tps[t_idx].extend(fp_zeros)
                continue

            max_ign_iou_tensor = (
                _box_iou_matrix(c_pred_boxes, ignored_boxes).max(dim=1).values
                if num_ignored > 0
                else None
            )

            # Fast path: only ignored GT present; vectorize ignore-hit filtering per threshold.
            if num_active == 0:
                assert max_ign_iou_tensor is not None
                max_ign_np = max_ign_iou_tensor.numpy()
                scores_np = c_pred_scores.numpy()
                in_sub_np = c_pred_in_subgroup.numpy()
                for t_idx, thr in enumerate(iou_thrs):
                    fp_scores = scores_np[(max_ign_np < thr) & in_sub_np].tolist()
                    if fp_scores:
                        per_thr_scores[t_idx].extend(fp_scores)
                        per_thr_tps[t_idx].extend([0] * len(fp_scores))
                continue

            iou_active_rows = _box_iou_matrix(c_pred_boxes, active_boxes).tolist()
            max_ign_iou = max_ign_iou_tensor.tolist() if max_ign_iou_tensor is not None else None
            scores_list = c_pred_scores.tolist()
            in_sub_list = c_pred_in_subgroup.tolist()

            for t_idx, thr in enumerate(iou_thrs):
                matched = [False] * num_active
                matched_count = 0
                thr_scores = per_thr_scores[t_idx]
                thr_tps = per_thr_tps[t_idx]
                for p_idx, score in enumerate(scores_list):
                    if matched_count < num_active:
                        best_iou = -1.0
                        best_gt = -1
                        for g_idx, val in enumerate(iou_active_rows[p_idx]):
                            if not matched[g_idx] and val > best_iou:
                                best_iou = val
                                best_gt = g_idx
                        if best_iou >= thr and best_gt >= 0:
                            matched[best_gt] = True
                            matched_count += 1
                            thr_scores.append(score)
                            thr_tps.append(1)
                            continue
                    # Check ignored GT before penalizing as FP.
                    ign_hit = max_ign_iou is not None and max_ign_iou[p_idx] >= thr
                    if not ign_hit and in_sub_list[p_idx]:
                        thr_scores.append(score)
                        thr_tps.append(0)

        for t_idx in range(num_thrs):
            scores_list = per_thr_scores[t_idx]
            if not scores_list:
                class_ap_by_thr[t_idx, cls_id] = 0.0
                class_ar_by_thr[t_idx, cls_id] = 0.0
                continue
            scores_arr = np.asarray(scores_list, dtype=np.float64)
            tps_arr = np.asarray(per_thr_tps[t_idx], dtype=np.float64)
            sort_idx = np.argsort(-scores_arr, kind="mergesort")
            tps_sorted = tps_arr[sort_idx]
            cum_tp = np.cumsum(tps_sorted)
            cum_fp = np.cumsum(1.0 - tps_sorted)
            recalls = cum_tp / float(total_gt)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            class_ap_by_thr[t_idx, cls_id] = _compute_ap_coco101(recalls, precisions)
            class_ar_by_thr[t_idx, cls_id] = float(recalls[-1]) if recalls.size else 0.0

    def _mean_valid(arr: np.ndarray) -> float:
        valid = arr[arr >= 0.0]
        return float(valid.mean()) if valid.size else -1.0

    idx_50 = [i for i, t in enumerate(iou_thrs) if math.isclose(t, 0.50, abs_tol=1e-6)]
    idx_75 = [i for i, t in enumerate(iou_thrs) if math.isclose(t, 0.75, abs_tol=1e-6)]

    per_class: dict[str, dict[str, Any]] = {}
    for cls_id, name in enumerate(class_names):
        cls_slice = class_ap_by_thr[:, cls_id]
        ap_50 = float(class_ap_by_thr[idx_50[0], cls_id]) if idx_50 else -1.0
        per_class[name] = {
            "ap": _mean_valid(cls_slice),
            "ap_50": ap_50,
            "num_gt": class_gt_counts[cls_id],
        }

    return {
        "map": _mean_valid(class_ap_by_thr),
        "map_50": _mean_valid(class_ap_by_thr[idx_50[0]]) if idx_50 else -1.0,
        "map_75": _mean_valid(class_ap_by_thr[idx_75[0]]) if idx_75 else -1.0,
        "mar_100": _mean_valid(class_ar_by_thr),
        "num_gt": int(sum(class_gt_counts)),
        "per_class": per_class,
    }


def _xyxy_to_xywh_list(box: Tensor) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box.tolist())
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


class DetectionEvaluator:
    """Accumulate predictions/targets across a validation or test split and compute metrics."""

    def __init__(
        self,
        class_names: Sequence[str],
        *,
        backend: str = "auto",
        iou_thresholds: Sequence[float] = DEFAULT_COCO_IOU_THRESHOLDS,
        apply_ignore_regions: bool = True,
        ignore_overlap_thresh: float = 0.5,
        compute_subgroups: bool = True,
        max_detections: int = 100,
        score_thresh: float | None = None,
    ) -> None:
        self.class_names = tuple(str(name) for name in class_names)
        self.num_classes = len(self.class_names)
        if self.num_classes == 0:
            raise ValueError("class_names must be non-empty")
        backend = backend.strip().lower()
        if backend not in {"auto", "coco", "simple"}:
            raise ValueError("backend must be 'auto', 'coco', or 'simple'")
        if backend == "coco" and not HAS_PYCOCOTOOLS:
            raise ImportError(
                "backend='coco' requires `pycocotools`. Install with `uv sync --group train` "
                "or use backend='simple'/'auto'."
            )
        self.backend = (
            "coco"
            if (backend == "auto" and HAS_PYCOCOTOOLS)
            else ("simple" if backend == "auto" else backend)
        )
        self.iou_thresholds = tuple(float(t) for t in iou_thresholds)
        self.apply_ignore_regions = bool(apply_ignore_regions)
        self.ignore_overlap_thresh = float(ignore_overlap_thresh)
        self.compute_subgroups = bool(compute_subgroups)
        self.max_detections = int(max_detections)
        self.score_thresh = score_thresh
        self.reset()

    def reset(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._seen_image_ids: set[int] = set()

    def update(
        self,
        predictions: Sequence[DetectionPrediction],
        targets: Sequence[TargetDict],
    ) -> None:
        if len(predictions) != len(targets):
            raise ValueError("predictions and targets must have equal batch length")
        for pred, target in zip(predictions, targets):
            image_id = int(target["image_id"])
            if image_id in self._seen_image_ids:
                raise ValueError(
                    f"Duplicate image_id={image_id} in evaluation pass; call reset() first"
                )
            self._seen_image_ids.add(image_id)

            pred_cpu = pred.cpu()
            gt_boxes = target["boxes"].detach().to(device="cpu", dtype=torch.float32)
            gt_labels = target["labels"].detach().to(device="cpu", dtype=torch.int64)
            ignored_regions = target.get("ignored_regions")
            if isinstance(ignored_regions, Tensor):
                ignored_regions = ignored_regions.detach().to(device="cpu", dtype=torch.float32)
            existing_ignored = target.get("is_ignored")
            if isinstance(existing_ignored, Tensor):
                existing_ignored = existing_ignored.detach().to(device="cpu", dtype=torch.bool)

            if self.apply_ignore_regions and ignored_regions is not None:
                pred_cpu = filter_ignored_detections(
                    pred_cpu,
                    ignored_regions,
                    threshold=self.ignore_overlap_thresh,
                )
                gt_ignored = mark_ignored_ground_truth(
                    gt_boxes,
                    ignored_regions,
                    existing_ignored=existing_ignored,
                    threshold=self.ignore_overlap_thresh,
                )
            else:
                gt_ignored = (
                    existing_ignored.clone()
                    if existing_ignored is not None
                    else torch.zeros((gt_boxes.shape[0],), dtype=torch.bool)
                )

            occ_ratio = target.get("occlusion_ratio")
            if isinstance(occ_ratio, Tensor):
                occ_ratio = occ_ratio.detach().to(device="cpu", dtype=torch.float32)
            occ_source = target.get("occlusion_source")
            if occ_source is not None:
                occ_source = [str(s) for s in occ_source]

            self._records.append(
                {
                    "image_id": image_id,
                    "original_size": tuple(int(v) for v in target["original_size"]),
                    "pred_boxes": pred_cpu.boxes,
                    "pred_scores": pred_cpu.scores,
                    "pred_labels": pred_cpu.labels,
                    "gt_boxes": gt_boxes,
                    "gt_labels": gt_labels,
                    "gt_ignored": gt_ignored,
                    "occlusion_ratio": occ_ratio,
                    "occlusion_source": occ_source,
                    "video_id": target.get("video_id"),
                }
            )

    def _compute_coco_primary(self) -> dict[str, Any]:
        """Run official pycocotools COCOeval on accumulated records."""
        categories = [{"id": idx + 1, "name": name} for idx, name in enumerate(self.class_names)]
        images = [
            {
                "id": rec["image_id"],
                "height": rec["original_size"][0],
                "width": rec["original_size"][1],
            }
            for rec in self._records
        ]
        annotations: list[dict[str, Any]] = []
        detections: list[dict[str, Any]] = []
        ann_id = 1
        gt_counts = {name: 0 for name in self.class_names}

        for rec in self._records:
            image_id = rec["image_id"]
            for box, label, is_ign in zip(rec["gt_boxes"], rec["gt_labels"], rec["gt_ignored"]):
                cls_idx = int(label.item())
                xywh = _xyxy_to_xywh_list(box)
                ign_flag = int(bool(is_ign.item()))
                if not ign_flag:
                    gt_counts[self.class_names[cls_idx]] += 1
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cls_idx + 1,
                        "bbox": xywh,
                        "area": xywh[2] * xywh[3],
                        "iscrowd": ign_flag,
                        "ignore": ign_flag,
                    }
                )
                ann_id += 1
            for box, score, label in zip(rec["pred_boxes"], rec["pred_scores"], rec["pred_labels"]):
                detections.append(
                    {
                        "image_id": image_id,
                        "category_id": int(label.item()) + 1,
                        "bbox": _xyxy_to_xywh_list(box),
                        "score": float(score.item()),
                    }
                )

        with redirect_stdout(StringIO()):
            gt_coco = COCO()
            gt_coco.dataset = {
                "info": {},
                "licenses": [],
                "images": images,
                "annotations": annotations,
                "categories": categories,
            }
            gt_coco.createIndex()

            if detections:
                dt_coco = gt_coco.loadRes(deepcopy(detections))
            else:
                dt_coco = COCO()
                dt_coco.dataset = {
                    "images": images,
                    "categories": categories,
                    "annotations": [],
                }
                dt_coco.createIndex()

            coco_eval = COCOeval(gt_coco, dt_coco, iouType="bbox")
            coco_eval.params.imgIds = sorted(self._seen_image_ids)
            coco_eval.params.iouThrs = np.asarray(self.iou_thresholds, dtype=np.float64)
            coco_eval.params.maxDets = [1, min(10, self.max_detections), self.max_detections]
            coco_eval.evaluate()
            coco_eval.accumulate()

        # COCOeval.summarize() assumes maxDets=100 for AP; read accumulated values directly.
        precision = coco_eval.eval["precision"]  # [T, R, K, A, M]
        recall = coco_eval.eval["recall"]  # [T, K, A, M]
        area_idx = coco_eval.params.areaRngLbl.index("all")
        max_det_idx = -1
        iou_thrs = coco_eval.params.iouThrs
        at_50 = np.isclose(iou_thrs, 0.50)
        at_75 = np.isclose(iou_thrs, 0.75)

        def _mean_valid(values: np.ndarray) -> float:
            valid = values[values >= 0]
            return float(valid.mean()) if valid.size else -1.0

        all_precision = precision[:, :, :, area_idx, max_det_idx]
        size_ap = {
            f"map_{name}": _mean_valid(
                precision[:, :, :, coco_eval.params.areaRngLbl.index(name), max_det_idx]
            )
            for name in ("small", "medium", "large")
        }

        per_class: dict[str, dict[str, Any]] = {}
        for k_idx, cat_id in enumerate(coco_eval.params.catIds):
            name = self.class_names[int(cat_id) - 1]
            cls_prec = precision[:, :, k_idx, area_idx, max_det_idx]
            valid = cls_prec[cls_prec >= 0]
            cls_50 = cls_prec[at_50]
            valid_50 = cls_50[cls_50 >= 0]
            per_class[name] = {
                "ap": float(valid.mean()) if valid.size else -1.0,
                "ap_50": float(valid_50.mean()) if valid_50.size else -1.0,
                "num_gt": gt_counts[name],
            }

        return {
            "map": _mean_valid(all_precision),
            "map_50": _mean_valid(all_precision[at_50]),
            "map_75": _mean_valid(all_precision[at_75]),
            **size_ap,
            "mar_100": _mean_valid(recall[:, :, area_idx, max_det_idx]),
            "per_class": per_class,
        }

    def _compute_subgroups(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Compute COCO size, DETRAC size, and UA-DETRAC occlusion subgroup metrics."""
        subgroups: dict[str, dict[str, dict[str, Any]]] = {}

        def _areas(boxes: Tensor) -> Tensor:
            return (boxes[:, 2] - boxes[:, 0]).clamp(min=0.0) * (boxes[:, 3] - boxes[:, 1]).clamp(
                min=0.0
            )

        # 1. COCO size bins on original image coordinates (Decision D4 primary)
        size_coco_specs = {
            "small": lambda area: area < (32.0 * 32.0),
            "medium": lambda area: (area >= (32.0 * 32.0)) & (area < (96.0 * 96.0)),
            "large": lambda area: area >= (96.0 * 96.0),
        }
        subgroups["size_coco"] = {
            label: self._summarize_subgroup(
                lambda rec, f=fn: f(_areas(rec["gt_boxes"])),
                lambda rec, f=fn: f(_areas(rec["pred_boxes"])),
            )
            for label, fn in size_coco_specs.items()
        }

        # 2. UA-DETRAC size bins on original image coordinates (Decision D4 secondary)
        size_detrac_specs = {
            "small": lambda area: area.sqrt() < 50.0,
            "medium": lambda area: (area.sqrt() >= 50.0) & (area.sqrt() <= 150.0),
            "large": lambda area: area.sqrt() > 150.0,
        }
        subgroups["size_detrac"] = {
            label: self._summarize_subgroup(
                lambda rec, f=fn: f(_areas(rec["gt_boxes"])),
                lambda rec, f=fn: f(_areas(rec["pred_boxes"])),
            )
            for label, fn in size_detrac_specs.items()
        }

        # 3. Occlusion level (Decision D5) when occlusion_ratio is supplied
        if any(rec["occlusion_ratio"] is not None for rec in self._records):

            def _occ_mask(rec: dict[str, Any], pred_fn: Callable[[Tensor], Tensor]) -> Tensor:
                occ = rec["occlusion_ratio"]
                if occ is None:
                    return torch.zeros((rec["gt_boxes"].shape[0],), dtype=torch.bool)
                return pred_fn(occ)

            subgroups["occlusion_level"] = {
                "none": self._summarize_subgroup(lambda r: _occ_mask(r, lambda o: o <= 0.0)),
                "partial": self._summarize_subgroup(
                    lambda r: _occ_mask(r, lambda o: (o > 0.0) & (o <= 0.5))
                ),
                "heavy": self._summarize_subgroup(lambda r: _occ_mask(r, lambda o: o > 0.5)),
            }

        # 4. Occlusion source (vehicle vs background, Decision D5)
        if any(rec["occlusion_source"] is not None for rec in self._records):

            def _source_mask(rec: dict[str, Any], target_src: str) -> Tensor:
                src = rec["occlusion_source"]
                if src is None:
                    return torch.zeros((rec["gt_boxes"].shape[0],), dtype=torch.bool)
                return torch.tensor([s == target_src for s in src], dtype=torch.bool)

            subgroups["occlusion_source"] = {
                source: self._summarize_subgroup(lambda r, s=source: _source_mask(r, s))
                for source in ("none", "vehicle", "background")
            }

        return subgroups

    def _summarize_subgroup(
        self,
        gt_filter_fn: Callable[[dict[str, Any]], Tensor],
        pred_filter_fn: Callable[[dict[str, Any]], Tensor] | None = None,
    ) -> dict[str, Any]:
        scored = _score_records_ignore_aware(
            self._records,
            num_classes=self.num_classes,
            class_names=self.class_names,
            iou_thresholds=self.iou_thresholds,
            max_detections=self.max_detections,
            gt_filter_fn=gt_filter_fn,
            pred_filter_fn=pred_filter_fn,
        )
        return {
            "map": scored["map"],
            "map_50": scored["map_50"],
            "mar_100": scored["mar_100"],
            "num_gt": scored["num_gt"],
        }

    def compute(self) -> dict[str, Any]:
        if not self._records:
            raise ValueError("No evaluation images collected; call update() before compute()")

        if self.backend == "coco":
            results = self._compute_coco_primary()
            subgroups = self._compute_subgroups() if self.compute_subgroups else {}
        else:
            primary = _score_records_ignore_aware(
                self._records,
                num_classes=self.num_classes,
                class_names=self.class_names,
                iou_thresholds=self.iou_thresholds,
                max_detections=self.max_detections,
            )
            subgroups = self._compute_subgroups() if self.compute_subgroups else {}
            size_coco = subgroups.get("size_coco", {})
            results = {
                "map": primary["map"],
                "map_50": primary["map_50"],
                "map_75": primary["map_75"],
                "map_small": size_coco.get("small", {}).get("map", -1.0),
                "map_medium": size_coco.get("medium", {}).get("map", -1.0),
                "map_large": size_coco.get("large", {}).get("map", -1.0),
                "mar_100": primary["mar_100"],
                "per_class": primary["per_class"],
            }

        results["num_images"] = len(self._records)
        results["backend"] = self.backend
        results["max_detections"] = self.max_detections
        results["iou_thresholds"] = list(self.iou_thresholds)
        if subgroups:
            results["subgroups"] = subgroups
        return results


def format_evaluation_report(results: dict[str, Any], *, global_step: int | None = None) -> str:
    """Format global, per-class and subgroup detection metrics as readable text."""

    def _fmt(value: float) -> str:
        return f"{value:.4f}" if math.isfinite(value) and value >= 0.0 else "N/A"

    title = "Eval" if global_step is None else f"Eval @ iter {global_step}"
    lines = [
        f"{title} ({results.get('num_images', 0)} images, backend={results.get('backend', 'unknown')})",
        f"  mAP @[0.50:0.95] : {_fmt(results['map'])}",
        f"  mAP @0.50        : {_fmt(results['map_50'])}",
        f"  mAP @0.75        : {_fmt(results['map_75'])}",
        f"  mAP small/med/lg : {_fmt(results['map_small'])} / {_fmt(results['map_medium'])} / {_fmt(results['map_large'])}",
        f"  mAR @{results.get('max_detections', 100):<11} : {_fmt(results['mar_100'])}",
    ]

    per_class = results.get("per_class", {})
    if per_class:
        width = max(10, *(len(name) for name in per_class))
        lines.append("")
        lines.append(f"  {'class':<{width}} | {'AP@[.50:.95]':>12} | {'AP@0.50':>8} | {'GT':>6}")
        for name, values in per_class.items():
            lines.append(
                f"  {name:<{width}} | {_fmt(values['ap']):>12} | {_fmt(values['ap_50']):>8} | {values['num_gt']:>6}"
            )

    subgroups = results.get("subgroups", {})
    for group_name, buckets in subgroups.items():
        lines.append("")
        lines.append(f"  subgroup: {group_name}")
        for bucket_name, stats in buckets.items():
            lines.append(
                f"    {bucket_name:<12} | mAP={_fmt(stats['map'])} | AP50={_fmt(stats['map_50'])} | GT={stats['num_gt']}"
            )
    return "\n".join(lines)
