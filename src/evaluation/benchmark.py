"""Inference latency, throughput, parameter count, and VRAM benchmarker.

Directly supports Proposal Goal #3 (accuracy, inference speed, computational
efficiency comparison across Faster R-CNN, FCOS, DETR, and YOLO) and AGENTS.md
Section 8 reproducibility requirements (recording device, batch size, input
resolution, warmup/measure counts, and latency percentiles).
"""

from __future__ import annotations

import platform
from dataclasses import asdict
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch

from src.config.experiment import ExperimentConfig
from src.detectors.base import BaseDetectorAdapter
from src.evaluation.evaluator import preserve_evaluation_state


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    return f"CPU ({platform.processor() or platform.machine()})"


def benchmark_detector(
    model: BaseDetectorAdapter,
    config: ExperimentConfig,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Measure latency (mean/std/p50/p95), FPS, params, and peak VRAM for one detector."""
    bench_cfg = config.benchmark
    target_device = torch.device(device or config.resolve_device())
    model = model.to(target_device)
    profile = model.model_info()

    height, width = bench_cfg.input_size or config.model.input_size
    batch_size = bench_cfg.batch_size
    synthetic_batch = [
        torch.rand((3, height, width), dtype=torch.float32, device=target_device)
        for _ in range(batch_size)
    ]

    is_cuda = target_device.type == "cuda"
    latencies_ms: list[float] = []

    with preserve_evaluation_state(model), torch.inference_mode():
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(target_device)

        for _ in range(bench_cfg.warmup_iters):
            model.predict(synthetic_batch)
        if is_cuda:
            torch.cuda.synchronize(target_device)

        for _ in range(bench_cfg.measure_iters):
            if is_cuda:
                torch.cuda.synchronize(target_device)
            started = perf_counter()
            model.predict(synthetic_batch)
            if is_cuda:
                torch.cuda.synchronize(target_device)
            latencies_ms.append((perf_counter() - started) * 1000.0)

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(target_device) / (1024 * 1024), 2)
            if is_cuda
            else None
        )

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_batch_ms = float(arr.mean())
    mean_image_ms = mean_batch_ms / float(batch_size)
    fps = 1000.0 / mean_image_ms if mean_image_ms > 0 else 0.0

    return {
        "experiment_id": config.experiment_id,
        "run_name": config.run_name,
        "profile": asdict(profile),
        "hardware": {
            "device": _device_label(target_device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "settings": {
            "batch_size": batch_size,
            "input_size": [height, width],
            "warmup_iters": bench_cfg.warmup_iters,
            "measure_iters": bench_cfg.measure_iters,
            "include_postprocess": bench_cfg.include_postprocess,
        },
        "timing": {
            "latency_mean_ms": round(mean_batch_ms, 4),
            "latency_std_ms": round(float(arr.std()), 4),
            "latency_p50_ms": round(float(np.percentile(arr, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
            "latency_per_image_ms": round(mean_image_ms, 4),
            "fps": round(fps, 2),
        },
        "memory": {
            "param_memory_mb": profile.param_memory_mb,
            "peak_vram_mb": peak_vram_mb,
        },
    }


def format_benchmark_markdown(reports: Sequence[dict[str, Any]]) -> str:
    """Format one or more benchmark reports into a Markdown comparison table."""
    lines = [
        "| Experiment | Architecture | Variant | Input (H×W) | Params (M) | Mean (ms) | P95 (ms) | FPS | Peak VRAM (MB) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        prof = report["profile"]
        timing = report["timing"]
        mem = report["memory"]
        h, w = report["settings"]["input_size"]
        params_m = prof["total_params"] / 1e6
        vram = f"{mem['peak_vram_mb']:.1f}" if mem["peak_vram_mb"] is not None else "CPU"
        lines.append(
            f"| {report['experiment_id']} | {prof['architecture']} | {prof['variant']} "
            f"| {h}×{w} | {params_m:.2f} | {timing['latency_mean_ms']:.2f} "
            f"| {timing['latency_p95_ms']:.2f} | {timing['fps']:.1f} | {vram} |"
        )
    return "\n".join(lines)
