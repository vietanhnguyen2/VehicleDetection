"""Benchmark trained detectors on one split: accuracy, size, and per-image latency.

One pass over the evaluation split with batch size 1 gives, for each trained run:

- accuracy: the regular DetectionEvaluator metrics (mAP@0.5, mAP@[.5:.95], subgroups);
- size: total parameters and an optional forward-pass GFLOPs count on one real image;
- speed: latency of `model.predict` per image (preprocess + forward + decode/NMS, image
  already on the device, CUDA synchronized) with mean/std/p50/p90/p95/p99 and FPS;
- memory: peak CUDA memory allocated/reserved while the model ran.

Models are benchmarked strictly one at a time and released before the next one is built,
so a single script can cover every architecture on a 16 GB Kaggle GPU. A CUDA
out-of-memory error is recorded for that run and the next run continues.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import platform
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from src.config.experiment import ExperimentConfig, load_experiment_config
from src.detectors.base import BaseDetectorAdapter
from src.detectors.registry import build_detector
from src.evaluation.evaluator import preserve_evaluation_state
from src.evaluation.metrics import DetectionEvaluator
from src.training.checkpointing import load_weights

logger = logging.getLogger(__name__)

RUN_CONFIG_NAME = "resolved_config.json"
DEFAULT_WEIGHTS_NAMES: tuple[str, ...] = ("best_weights.pth", "final_weights.pth")
# Large image folders never hold run outputs; skipping them keeps discovery fast on Kaggle.
_SKIP_DIR_NAMES = frozenset(
    {"DETRAC-Images", "images", "train", "valid", "val", "test", "val_samples", "__pycache__"}
)
LATENCY_PERCENTILES: tuple[int, ...] = (50, 90, 95, 99)


@dataclass(frozen=True)
class RunSpec:
    """One trained run to benchmark: its saved config and the weights to load."""

    name: str
    config_path: Path
    weights_path: Path
    overrides: tuple[str, ...] = field(default=())


def discover_runs(
    search_root: str | Path,
    *,
    weights_names: Sequence[str] = DEFAULT_WEIGHTS_NAMES,
    max_depth: int = 8,
) -> list[RunSpec]:
    """Find training output folders (`resolved_config.json` + `checkpoints/<weights>`).

    The run name is the saved `experiment_id`; duplicates get the parent folder name
    appended so two uploads of the same experiment stay distinguishable.
    """
    root = Path(search_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Run search root does not exist: {root}")
    found: list[tuple[str, Path, Path]] = []
    base_depth = len(root.parts)
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        depth = len(current_path.parts) - base_depth
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIR_NAMES and depth < max_depth
        )
        if RUN_CONFIG_NAME not in filenames:
            continue
        weights = next(
            (
                current_path / "checkpoints" / name
                for name in weights_names
                if (current_path / "checkpoints" / name).is_file()
            ),
            None,
        )
        if weights is None:
            logger.warning("Skipping %s: no %s in checkpoints/", current_path, "/".join(weights_names))
            continue
        config_path = current_path / RUN_CONFIG_NAME
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        found.append((str(raw.get("experiment_id") or current_path.name), config_path, weights))

    counts: dict[str, int] = {}
    for name, _, _ in found:
        counts[name] = counts.get(name, 0) + 1
    runs = []
    for name, config_path, weights in sorted(found, key=lambda item: (item[0], str(item[1]))):
        upload = config_path.parent.relative_to(root).parts[0] if config_path.parent != root else root.name
        unique = name if counts[name] == 1 else f"{name}@{upload}"
        runs.append(RunSpec(name=unique, config_path=config_path, weights_path=weights))
    return runs


def benchmark_overrides(
    *,
    dataset_root: str | Path | None = None,
    split_config: str | Path | None = None,
    test_stride: int | None = None,
    val_stride: int | None = None,
    num_workers: int = 0,
    device: str | None = None,
) -> list[str]:
    """Config overrides that make a saved training config safe to re-evaluate elsewhere.

    Pretrained downloads are disabled (the trained weights already hold every parameter)
    and evaluation is forced to batch size 1 so latency is per image and VRAM stays low.
    """
    overrides = [
        "model.pretrained=false",
        "model.pretrained_backbone=false",
        "model.weights=null",
        "loader.eval_batch_size=1",
        f"loader.num_workers={int(num_workers)}",
        "loader.pin_memory=false",
    ]
    if dataset_root is not None:
        overrides.append(f"data.root={json.dumps(Path(dataset_root).as_posix())}")
    if split_config is not None:
        overrides.append(f"data.split_config={json.dumps(Path(split_config).as_posix())}")
    if test_stride is not None:
        overrides.append(f"data.test_stride={int(test_stride)}")
    if val_stride is not None:
        overrides.append(f"data.val_stride={int(val_stride)}")
    if device is not None:
        overrides.append(f"device={device}")
    return overrides


def load_run_config(run: RunSpec, extra_overrides: Sequence[str] = ()) -> ExperimentConfig:
    return load_experiment_config(run.config_path, overrides=[*run.overrides, *extra_overrides])


def build_trained_detector(config: ExperimentConfig, weights_path: str | Path) -> BaseDetectorAdapter:
    model = build_detector(config.model)
    load_weights(model, weights_path, strict=True)
    return model


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    return {
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def measure_gflops(
    model: BaseDetectorAdapter,
    image: torch.Tensor,
    *,
    score_thresh: float | None = None,
) -> float | None:
    """Forward-pass GFLOPs for one image via torch's FlopCounterMode (conv/matmul ops).

    Ops the counter does not model (NMS, sorting, indexing) are not included. Returns
    None when the counter is unavailable or the model cannot be traced by it.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:  # pragma: no cover - torch < 2.1
        return None
    try:
        with preserve_evaluation_state(model), torch.inference_mode():
            counter = FlopCounterMode(display=False)
            with counter:
                model.predict([image], score_thresh=score_thresh)
        return round(counter.get_total_flops() / 1e9, 3)
    except Exception as error:  # noqa: BLE001 - FLOPs are optional, never fail the run
        logger.warning("GFLOPs measurement failed: %s", error)
        return None


def latency_stats(latencies_ms: Sequence[float]) -> dict[str, float | int]:
    """Summarize per-image latencies (milliseconds) into mean/std/percentiles and FPS."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("No latency samples were recorded")
    mean = float(arr.mean())
    stats: dict[str, float | int] = {
        "num_timed_images": int(arr.size),
        "latency_mean_ms": round(mean, 4),
        "latency_std_ms": round(float(arr.std()), 4),
        "latency_min_ms": round(float(arr.min()), 4),
        "latency_max_ms": round(float(arr.max()), 4),
    }
    for q in LATENCY_PERCENTILES:
        stats[f"latency_p{q}_ms"] = round(float(np.percentile(arr, q)), 4)
    stats["fps_mean"] = round(1000.0 / mean, 2) if mean > 0 else 0.0
    p50 = float(stats["latency_p50_ms"])
    stats["fps_p50"] = round(1000.0 / p50, 2) if p50 > 0 else 0.0
    return stats


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_with_timing(
    model: BaseDetectorAdapter,
    loader: Iterable,
    evaluator: DetectionEvaluator,
    *,
    device: torch.device,
    warmup_iters: int = 20,
    max_images: int | None = None,
    use_amp: bool = False,
    log_every: int = 500,
) -> tuple[dict[str, Any], list[float]]:
    """Run one batch-size-1 pass: time every `predict` call and feed the evaluator.

    Warmup repeats the first image `warmup_iters` times before timing starts, so every
    evaluated image is also a timed image. Data loading and the host-to-device copy are
    outside the timed region; preprocessing, forward and postprocessing are inside it.
    """
    # Same rule as evaluate_detector: evaluation.score_thresh (e.g. 0.001 for YOLO26m) when set,
    # otherwise the detector's own model.score_thresh.
    score_thresh = evaluator.score_thresh
    evaluator.reset()
    latencies: list[float] = []
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.float16)
        if use_amp and device.type == "cuda"
        else nullcontext()
    )
    started = perf_counter()
    num_images = 0
    with preserve_evaluation_state(model), torch.inference_mode(), amp_ctx:
        for images, targets in loader:
            if max_images is not None and num_images >= max_images:
                break
            if len(images) != 1:
                raise ValueError("evaluate_with_timing requires a DataLoader with batch_size=1")
            image = images[0].to(device, non_blocking=False)
            if num_images == 0:
                for _ in range(warmup_iters):
                    model.predict([image], score_thresh=score_thresh)
            _sync(device)
            t0 = perf_counter()
            predictions = model.predict([image], score_thresh=score_thresh)
            _sync(device)
            latencies.append((perf_counter() - t0) * 1000.0)
            evaluator.update(predictions, targets)
            num_images += 1
            if log_every and num_images % log_every == 0:
                logger.info(
                    "  %d images | last %.1f ms | median so far %.1f ms | %.1fs elapsed",
                    num_images,
                    latencies[-1],
                    float(np.median(latencies)),
                    perf_counter() - started,
                )
    if num_images == 0:
        raise ValueError("Evaluation loader yielded zero images")
    metrics = evaluator.compute()
    metrics["score_thresh"] = (
        model.model_config.score_thresh if score_thresh is None else score_thresh
    )
    metrics["eval_seconds"] = round(perf_counter() - started, 2)
    return metrics, latencies


def release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "python": platform.python_version(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mb"] = round(props.total_memory / (1024 * 1024), 1)
    else:
        info["cpu"] = platform.processor() or platform.machine()
    return info


def benchmark_run(
    run: RunSpec,
    *,
    split: str = "test",
    extra_overrides: Sequence[str] = (),
    warmup_iters: int = 20,
    max_images: int | None = None,
    use_amp: bool = False,
    measure_flops: bool = True,
) -> dict[str, Any]:
    """Benchmark one run end to end. The model and loader are released before returning."""
    from src.data import build_dataloaders
    from src.training import build_evaluator

    config = load_run_config(run, extra_overrides)
    device = torch.device(config.resolve_device())
    loaders = build_dataloaders(config)
    loader = loaders.test if split == "test" else loaders.val
    if loader is None:
        raise ValueError(f"Dataset {config.data.dataset!r} has no {split!r} split")

    model = None
    try:
        release_cuda_memory()
        model = build_trained_detector(config, run.weights_path).to(device).eval()
        params = count_parameters(model)

        evaluator = build_evaluator(config)
        effective_score_thresh = (
            evaluator.score_thresh
            if evaluator.score_thresh is not None
            else config.model.score_thresh
        )

        first_image = loader.dataset[0][0].to(device)
        gflops = (
            measure_gflops(model, first_image, score_thresh=evaluator.score_thresh)
            if measure_flops
            else None
        )
        del first_image
        release_cuda_memory()

        metrics, latencies = evaluate_with_timing(
            model,
            loader,
            evaluator,
            device=device,
            warmup_iters=warmup_iters,
            max_images=max_images,
            use_amp=use_amp,
        )
        memory: dict[str, float | None] = {"peak_allocated_mb": None, "peak_reserved_mb": None}
        if device.type == "cuda":
            memory = {
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
            }
        sample_h, sample_w = loader.dataset[0][0].shape[-2:]
        return {
            "name": run.name,
            "status": "ok",
            "experiment_id": config.experiment_id,
            "architecture": config.model.architecture,
            "variant": config.model.variant,
            "dataset": config.data.dataset,
            "split": split,
            "num_images": metrics["num_images"],
            "image_size_hw": [int(sample_h), int(sample_w)],
            "score_thresh": effective_score_thresh,
            "precision": "fp16-autocast" if use_amp and device.type == "cuda" else "fp32",
            "config_path": str(run.config_path),
            "weights_path": str(run.weights_path),
            "params": params,
            "gflops": gflops,
            "timing": latency_stats(latencies),
            "memory": memory,
            "hardware": hardware_info(device),
            "metrics": metrics,
            "latencies_ms": [round(v, 4) for v in latencies],
        }
    finally:
        del model, loader, loaders
        release_cuda_memory()


def failed_result(run: RunSpec, error: BaseException) -> dict[str, Any]:
    is_oom = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
    return {
        "name": run.name,
        "status": "oom" if is_oom else "error",
        "error": f"{type(error).__name__}: {error}",
        "config_path": str(run.config_path),
        "weights_path": str(run.weights_path),
    }


def _num(value: Any, fmt: str) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or value < 0)):
        return "N/A"
    return format(value, fmt)


SUMMARY_COLUMNS: tuple[str, ...] = (
    "name",
    "architecture",
    "dataset",
    "split",
    "num_images",
    "image_h",
    "image_w",
    "params_m",
    "gflops",
    "map_50",
    "map",
    "map_75",
    "map_small",
    "latency_mean_ms",
    "latency_std_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "fps_mean",
    "peak_vram_mb",
    "precision",
    "gpu",
    "status",
)


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten one benchmark result into the comparison-table columns."""
    if result.get("status") != "ok":
        return {
            "name": result["name"],
            "dataset": result.get("dataset", "failed"),
            "status": result.get("status", "error"),
        }
    metrics = result["metrics"]
    timing = result["timing"]
    h, w = result["image_size_hw"]
    return {
        "name": result["name"],
        "architecture": result["architecture"],
        "dataset": result["dataset"],
        "split": result["split"],
        "num_images": result["num_images"],
        "image_h": h,
        "image_w": w,
        "params_m": round(result["params"]["total_params"] / 1e6, 3),
        "gflops": result["gflops"],
        "map_50": metrics.get("map_50"),
        "map": metrics.get("map"),
        "map_75": metrics.get("map_75"),
        "map_small": metrics.get("map_small"),
        "latency_mean_ms": timing["latency_mean_ms"],
        "latency_std_ms": timing["latency_std_ms"],
        "latency_p50_ms": timing["latency_p50_ms"],
        "latency_p95_ms": timing["latency_p95_ms"],
        "latency_p99_ms": timing["latency_p99_ms"],
        "fps_mean": timing["fps_mean"],
        "peak_vram_mb": result["memory"]["peak_allocated_mb"],
        "precision": result["precision"],
        "gpu": result["hardware"].get("gpu_name") or result["hardware"].get("cpu"),
        "status": "ok",
    }


def format_comparison_markdown(results: Sequence[dict[str, Any]]) -> str:
    """Markdown table grouped by dataset: mAP@0.5, params, and per-image inference time."""
    header = (
        "| Model | Arch | Images | Params (M) | GFLOPs | mAP@0.5 | mAP@[.5:.95] | AP_small "
        "| Mean (ms/img) | P50 (ms) | P95 (ms) | P99 (ms) | FPS | Peak VRAM (MB) |"
    )
    divider = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [summary_row(r) for r in results]
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row.get("dataset", "failed")), []).append(row)

    blocks: list[str] = []
    for dataset, group in sorted(by_dataset.items()):
        lines = [f"### {dataset}", "", header, divider]
        for row in sorted(group, key=lambda r: r["name"]):
            if row["status"] != "ok":
                lines.append(f"| {row['name']} | {row['status'].upper()} |" + " |" * 12)
                continue
            lines.append(
                f"| {row['name']} | {row['architecture']} | {row['num_images']} "
                f"| {_num(row['params_m'], '.2f')} | {_num(row['gflops'], '.1f')} "
                f"| {_num(row['map_50'], '.4f')} | {_num(row['map'], '.4f')} | {_num(row['map_small'], '.4f')} "
                f"| {_num(row['latency_mean_ms'], '.2f')} | {_num(row['latency_p50_ms'], '.2f')} "
                f"| {_num(row['latency_p95_ms'], '.2f')} | {_num(row['latency_p99_ms'], '.2f')} "
                f"| {_num(row['fps_mean'], '.1f')} | {_num(row['peak_vram_mb'], '.0f')} |"
            )
        blocks.append("\n".join(lines))
    ok = [r for r in results if r.get("status") == "ok"]
    if ok:
        first = ok[0]
        blocks.append(
            f"Hardware: {first['hardware'].get('gpu_name') or first['hardware'].get('cpu')} | "
            f"torch {first['hardware']['torch_version']} | batch size 1 | {first['precision']} | "
            f"cudnn.benchmark={'on' if first['hardware'].get('cudnn_benchmark') else 'off'} | "
            "latency = model.predict (preprocess + forward + postprocess/NMS), image already on device, "
            "data loading excluded. GFLOPs = torch FlopCounterMode (2 FLOPs per multiply-add, NMS not counted)."
        )
    return "\n\n".join(blocks)
