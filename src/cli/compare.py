"""Benchmark trained detectors: mAP, parameters, GFLOPs and per-image inference time.

Every run is evaluated on the same split with batch size 1; each image's `predict` call
is timed (CUDA synchronized), so one pass yields accuracy and latency percentiles together.
Models are loaded one at a time and released afterwards, so the same command covers every
architecture on a 16 GB GPU. Per-run JSON files are written as soon as a run finishes;
`--skip-existing` resumes an interrupted session.

Usage:
    # Discover every training output folder (resolved_config.json + checkpoints/best_weights.pth)
    uv run python -m src.cli.compare --runs-root /kaggle/input         --data-root ua_detrac=/kaggle/input/datasets/bratjay/ua-detrac-orig         --data-root soict=/kaggle/input/datasets/phamduccuong05/soict-hackathon-coco         --split-config configs/ua_detrac_split.json --test-stride ua_detrac=10         --output-dir outputs/model_benchmark

    # Or name runs explicitly
    uv run python -m src.cli.compare --run outputs/exp02_fcos_r50_fpn/resolved_config.json         outputs/exp02_fcos_r50_fpn/checkpoints/best_weights.pth --data-root ua_detrac=data/raw/UA-DETRAC
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

from src.evaluation.model_benchmark import (
    DEFAULT_WEIGHTS_NAMES,
    SUMMARY_COLUMNS,
    RunSpec,
    benchmark_overrides,
    benchmark_run,
    discover_runs,
    failed_result,
    format_comparison_markdown,
    load_run_config,
    release_cuda_memory,
    summary_row,
)

logger = logging.getLogger(__name__)


def _key_value(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Expected DATASET=VALUE, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip().lower(), value.strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs-root", action="append", default=[], help="Folder to search for runs (repeatable)")
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        default=[],
        metavar=("CONFIG", "WEIGHTS"),
        help="Explicit run: config (YAML/JSON) and weights path (repeatable)",
    )
    parser.add_argument(
        "--weights-name",
        action="append",
        default=None,
        help=f"Weights file names to look for in checkpoints/, in order (default: {', '.join(DEFAULT_WEIGHTS_NAMES)})",
    )
    parser.add_argument("--only", action="append", default=[], help="Keep runs whose name contains this text")
    parser.add_argument("--data-root", action="append", type=_key_value, default=[], help="DATASET=PATH")
    parser.add_argument("--split-config", default=None, help="UA-DETRAC split JSON (overrides the saved path)")
    parser.add_argument("--test-stride", action="append", type=_key_value, default=[], help="DATASET=N")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=None, help="Limit images per run (smoke tests)")
    parser.add_argument("--amp", action="store_true", help="Time with fp16 autocast instead of fp32")
    parser.add_argument("--no-flops", action="store_true", help="Skip the GFLOPs count")
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Set torch.backends.cudnn.benchmark=True (cuDNN picks the fastest conv per input shape)",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="Override device (cuda, cuda:0, cpu)")
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated devices, e.g. cuda:0,cuda:1: one worker process per device, each "
        "benchmarking its share of the runs one model at a time (latency stays single-model per GPU)",
    )
    parser.add_argument(
        "--run-name", action="append", default=[], help="Keep only the run with exactly this name (repeatable)"
    )
    parser.add_argument("--output-dir", default="outputs/model_benchmark")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse finished per-run JSON files")
    parser.add_argument("--list", action="store_true", help="Only list the runs that would be benchmarked")
    return parser


def collect_runs(args: argparse.Namespace) -> list[RunSpec]:
    weights_names = tuple(args.weights_name) if args.weights_name else DEFAULT_WEIGHTS_NAMES
    runs: list[RunSpec] = []
    for root in args.runs_root:
        runs.extend(discover_runs(root, weights_names=weights_names))
    for config_path, weights_path in args.run:
        config, weights = Path(config_path), Path(weights_path)
        if not config.is_file() or not weights.is_file():
            raise FileNotFoundError(f"Missing config or weights: {config}, {weights}")
        raw = load_run_config(RunSpec("tmp", config, weights))
        runs.append(RunSpec(name=raw.experiment_id, config_path=config, weights_path=weights))
    if args.only:
        runs = [r for r in runs if any(token in r.name for token in args.only)]
    if args.run_name:
        wanted = set(args.run_name)
        runs = [r for r in runs if r.name in wanted]
    names = [r.name for r in runs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Duplicate run names: {duplicates}; use --only or explicit --run")
    return runs


def run_json_path(runs_dir: Path, name: str) -> Path:
    return runs_dir / f"{name.replace('/', '_').replace('@', '__')}.json"


def assign_runs(runs: Sequence[tuple[str, str]], num_workers: int) -> list[list[str]]:
    """Deal (name, dataset) runs round-robin, dataset by dataset, so each worker gets a similar mix."""
    groups: list[list[str]] = [[] for _ in range(num_workers)]
    slot = 0
    for dataset in sorted({dataset for _, dataset in runs}):
        for name in sorted(name for name, d in runs if d == dataset):
            groups[slot % num_workers].append(name)
            slot += 1
    return groups


def _strip_options(argv: Sequence[str], options: set[str]) -> list[str]:
    """Drop "--opt value" and "--opt=value" for every option in options."""
    out: list[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token in options:
            skip_next = True
            continue
        if "=" in token and token.split("=", 1)[0] in options:
            continue
        out.append(token)
    return out


def _worker_env_and_device(device: str) -> tuple[dict[str, str], str]:
    """Pin a CUDA worker to one physical GPU (it sees it as cuda:0); CPU workers run unchanged."""
    env = dict(os.environ)
    if not device.startswith("cuda"):
        return env, device
    index = device.split(":", 1)[1] if ":" in device else "0"
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible:
        index = visible.split(",")[int(index)].strip()
    env["CUDA_VISIBLE_DEVICES"] = index
    return env, "cuda:0"


def run_parallel(raw_argv: Sequence[str], runs: list[RunSpec], devices: list[str], output_dir: Path) -> int:
    """Benchmark runs on several devices at once: one subprocess per device, merged summary at the end."""
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = [(run.name, load_run_config(run).data.dataset) for run in runs]
    base_argv = _strip_options(raw_argv, {"--devices", "--device", "--run-name"})
    workers = []
    for index, (device, names) in enumerate(zip(devices, assign_runs(datasets, len(devices)))):
        if not names:
            continue
        env, worker_device = _worker_env_and_device(device)
        argv = [*base_argv, "--device", worker_device]
        for name in names:
            argv += ["--run-name", name]
        tag = f"worker{index}_{device.replace(':', '')}"
        log_path = output_dir / f"{tag}.log"
        handle = log_path.open("wb")
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "src.cli.compare", *argv],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        workers.append({"tag": tag, "process": process, "log": log_path, "handle": handle, "offset": 0})
        logger.info("%s on %s: %s", tag, device, ", ".join(names))

    def drain() -> None:
        for worker in workers:
            with worker["log"].open("rb") as log:
                log.seek(worker["offset"])
                chunk = log.read()
            end = chunk.rfind(b"\n") + 1
            if end == 0:
                continue
            worker["offset"] += end
            for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
                print(f"[{worker['tag']}] {line}", flush=True)

    while any(worker["process"].poll() is None for worker in workers):
        drain()
        time.sleep(2.0)
    drain()
    for worker in workers:
        worker["handle"].close()
        if worker["process"].returncode not in (0, 1):
            logger.error("%s exited with code %s; see %s", worker["tag"], worker["process"].returncode, worker["log"])

    results = []
    for run in runs:
        path = run_json_path(output_dir / "runs", run.name)
        if path.is_file():
            results.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            results.append(failed_result(run, RuntimeError(f"worker produced no result; see {output_dir}/*.log")))
    table = write_summary(results, output_dir)
    print(table)
    logger.info("Merged %d runs from %d workers into %s", len(results), len(workers), output_dir)
    workers_ok = all(worker["process"].returncode == 0 for worker in workers)
    return 0 if workers_ok and all(r["status"] == "ok" for r in results) else 1


def write_summary(results: list[dict], output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in r.items() if k != "latencies_ms"} for r in results]
    (output_dir / "summary.json").write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            writer.writerow(summary_row(result))
    table = format_comparison_markdown(results)
    (output_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    return table


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.runs_root and not args.run:
        parser.error("Give at least one --runs-root or --run")
    if args.warmup_iters < 0:
        parser.error("--warmup-iters must be >= 0")

    runs = collect_runs(args)
    if not runs:
        parser.error("No runs found (need resolved_config.json + checkpoints/<weights>.pth)")
    for run in runs:
        logger.info("Run %-40s config=%s weights=%s", run.name, run.config_path, run.weights_path)
    if args.list:
        return 0

    devices = [d.strip() for d in (args.devices or "").split(",") if d.strip()]
    if len(devices) > 1:
        raw_argv = list(sys.argv[1:] if argv is None else argv)
        return run_parallel(raw_argv, runs, devices, Path(args.output_dir))
    if devices:
        args.device = devices[0]

    # Recorded per run in hardware.cudnn_benchmark. Warmup on the first image absorbs the
    # autotuning for fixed-size inputs; a dataset with many image sizes retunes on each new size.
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)

    data_roots = dict(args.data_root)
    test_strides = {k: int(v) for k, v in args.test_stride}
    output_dir = Path(args.output_dir)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for index, run in enumerate(runs, start=1):
        run_json = run_json_path(runs_dir, run.name)
        if args.skip_existing and run_json.is_file():
            previous = json.loads(run_json.read_text(encoding="utf-8"))
            if previous.get("status") == "ok":
                logger.info("[%d/%d] %s: reusing %s", index, len(runs), run.name, run_json)
                results.append(previous)
                continue

        saved = load_run_config(run)
        dataset = saved.data.dataset
        if dataset not in data_roots and not Path(saved.data.root).exists():
            message = f"No dataset root for {dataset!r}: pass --data-root {dataset}=PATH"
            logger.error("[%d/%d] %s: %s", index, len(runs), run.name, message)
            result = failed_result(run, FileNotFoundError(message))
            result["dataset"] = dataset
            run_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            results.append(result)
            continue
        overrides = benchmark_overrides(
            dataset_root=data_roots.get(dataset),
            split_config=args.split_config if dataset == "ua_detrac" else None,
            test_stride=test_strides.get(dataset),
            num_workers=args.num_workers,
            device=args.device,
        )
        logger.info("[%d/%d] %s on %s/%s", index, len(runs), run.name, dataset, args.split)
        try:
            result = benchmark_run(
                run,
                split=args.split,
                extra_overrides=overrides,
                warmup_iters=args.warmup_iters,
                max_images=args.max_images,
                use_amp=args.amp,
                measure_flops=not args.no_flops,
            )
        except Exception as error:  # noqa: BLE001 - one failing model must not stop the others
            logger.exception("%s failed", run.name)
            result = failed_result(run, error)
            result["dataset"] = dataset
        release_cuda_memory()

        run_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        results.append(result)
        if result["status"] == "ok":
            t = result["timing"]
            logger.info(
                "%s | mAP50=%.4f | params=%.2fM | mean=%.2f ms | p50=%.2f | p99=%.2f | %.1f FPS | peak=%s MB",
                run.name,
                result["metrics"]["map_50"],
                result["params"]["total_params"] / 1e6,
                t["latency_mean_ms"],
                t["latency_p50_ms"],
                t["latency_p99_ms"],
                t["fps_mean"],
                result["memory"]["peak_allocated_mb"],
            )
        write_summary(results, output_dir)

    table = write_summary(results, output_dir)
    print(table)
    logger.info("Saved summary.{json,csv,md} and per-run JSON in %s", output_dir)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
