"""Early stopping, atomic JSONL training history, and dynamic loss plotting."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


class EarlyStopping:
    """Patience-based stopping counter tracking validation checks (not raw iterations)."""

    def __init__(self, patience: int = 5, min_delta: float = 0.001) -> None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError("patience must be a non-negative integer")
        if isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best_score: float | None = None
        self.bad_validations = 0

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad_validations >= self.patience

    def update(self, score: float) -> bool:
        """Update stopping state; return True if score improved beyond min_delta."""
        if self.patience == 0 or not math.isfinite(score) or score < 0.0:
            return False
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = float(score)
            self.bad_validations = 0
            return True
        self.bad_validations += 1
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_score": self.best_score,
            "bad_validations": self.bad_validations,
            "patience": self.patience,
            "min_delta": self.min_delta,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        score = state["best_score"]
        count = state["bad_validations"]
        if score is not None and (not math.isfinite(score) or score < 0.0):
            raise ValueError("invalid early-stopping best_score")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("invalid early-stopping bad_validations")
        self.best_score = None if score is None else float(score)
        self.bad_validations = count
        if state.get("patience") != self.patience or state.get("min_delta") != self.min_delta:
            self.best_score = None
            self.bad_validations = 0


class TrainingHistory:
    """Append-only JSONL history with atomic truncation on resume."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.records: list[dict[str, Any]] = []

    def prepare(self, global_step: int, *, validation_pending: bool = False) -> None:
        """Truncate records after `global_step` when resuming, or start clean at step 0."""
        self.records = []
        if self.path is None:
            return
        if global_step > 0 and self.path.is_file():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines) - 1:
                        break
                    raise
                if row["global_step"] > global_step:
                    continue
                if (
                    validation_pending
                    and row["event"] == "validation"
                    and row["global_step"] == global_step
                ):
                    continue
                self.records.append(row)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                for row in self.records:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def append(self, event: str, global_step: int, **values: Any) -> None:
        row = {"event": event, "global_step": int(global_step), **values}
        if any(
            rec["event"] == event and rec["global_step"] == int(global_step)
            for rec in reversed(self.records)
        ):
            return
        serialized = json.dumps(row, allow_nan=False)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(serialized + "\n")
        self.records.append(row)


def plot_loss_history(
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    smoothing_window: int = 5,
):
    """Plot training losses, learning rates, and validation metrics from JSONL history."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if (
        isinstance(smoothing_window, bool)
        or not isinstance(smoothing_window, int)
        or smoothing_window <= 0
    ):
        raise ValueError("smoothing_window must be a positive integer")
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows = sorted(
        (row for row in rows if row["event"] == "train" and row.get("losses")),
        key=lambda row: row["global_step"],
    )
    if not train_rows:
        raise ValueError("History contains no training loss records")

    loss_keys = sorted(
        {key for row in train_rows for key in row["losses"]},
        key=lambda name: (name != "total", name),
    )
    validation_rows = sorted(
        (row for row in rows if row["event"] == "validation" and row.get("metrics")),
        key=lambda row: row["global_step"],
    )
    metric_keys = sorted(
        {
            key
            for row in validation_rows
            for key, value in row["metrics"].items()
            if value is not None and math.isfinite(value) and value >= 0
        }
    )
    rate_rows = [row for row in train_rows if row.get("learning_rates")]
    panel_count = len(loss_keys) + bool(metric_keys) + bool(rate_rows)
    steps = [row["global_step"] for row in train_rows]
    ncols = min(2, panel_count)
    nrows = math.ceil(panel_count / ncols)
    figure = Figure(figsize=(6 * ncols, 3.8 * nrows))
    FigureCanvasAgg(figure)
    axes = figure.subplots(nrows, ncols, sharex=True)
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for axis, key in zip(axes_list, loss_keys):
        values = [float(row["losses"].get(key, float("nan"))) for row in train_rows]
        smoothed = [
            sum(values[max(0, i - smoothing_window + 1) : i + 1]) / min(i + 1, smoothing_window)
            for i in range(len(values))
        ]
        axis.plot(steps, values, alpha=0.35, label="Batch loss")
        axis.plot(steps, smoothed, label=f"Mean({smoothing_window})")
        axis.set_title(key)
        axis.set_xlabel("Global iteration")
        axis.set_ylabel("Loss")
        axis.grid(alpha=0.25)
        axis.legend()
    next_panel = len(loss_keys)
    if metric_keys:
        axis = axes_list[next_panel]
        next_panel += 1
        for key in metric_keys:
            values = [
                (row["global_step"], row["metrics"].get(key))
                for row in validation_rows
                if row["metrics"].get(key) is not None and row["metrics"][key] >= 0
            ]
            axis.plot(
                [step for step, _ in values], [value for _, value in values], marker="o", label=key
            )
        axis.set_title("Validation metrics")
        axis.set_xlabel("Global iteration")
        axis.set_ylabel("AP / AR")
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.25)
        axis.legend()
    if rate_rows:
        axis = axes_list[next_panel]
        for group_index in range(max(len(row["learning_rates"]) for row in rate_rows)):
            values = [
                (row["global_step"], row["learning_rates"][group_index])
                for row in rate_rows
                if group_index < len(row["learning_rates"])
            ]
            axis.plot(
                [step for step, _ in values],
                [value for _, value in values],
                label=f"Group {group_index}",
            )
        axis.set_title("Learning rate")
        axis.set_xlabel("Global iteration")
        axis.set_ylabel("Learning rate")
        axis.grid(alpha=0.25)
        axis.legend()
    for unused in axes_list[panel_count:]:
        unused.set_visible(False)

    figure.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(out, dpi=150)
    return figure
