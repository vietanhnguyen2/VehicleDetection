"""Detection evaluation metrics, ignore-region filtering, and speed benchmarking."""

from src.evaluation.benchmark import benchmark_detector, format_benchmark_markdown
from src.evaluation.evaluator import evaluate_detector, preserve_evaluation_state
from src.evaluation.ignore import (
    box_ignore_fraction,
    filter_ignored_detections,
    mark_ignored_ground_truth,
)
from src.evaluation.metrics import (
    HAS_PYCOCOTOOLS,
    DetectionEvaluator,
    format_evaluation_report,
)
from src.evaluation.model_benchmark import (
    RunSpec,
    benchmark_run,
    discover_runs,
    format_comparison_markdown,
)

__all__ = [
    "DetectionEvaluator",
    "HAS_PYCOCOTOOLS",
    "RunSpec",
    "benchmark_detector",
    "benchmark_run",
    "discover_runs",
    "format_comparison_markdown",
    "box_ignore_fraction",
    "evaluate_detector",
    "filter_ignored_detections",
    "format_benchmark_markdown",
    "format_evaluation_report",
    "mark_ignored_ground_truth",
    "preserve_evaluation_state",
]
