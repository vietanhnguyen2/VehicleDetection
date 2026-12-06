"""Check monitor artifacts, resume history, and console/file logs."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from src.training import TrainingHistory, build_training, configure_training_logging
from src.training.monitor import plot_loss_history


def test_plot_training_history_contains_losses_metrics_and_lr(tmp_path):
    history = TrainingHistory(tmp_path / "history.jsonl")
    history.prepare(0)
    history.append("train", 1, losses={"total": 3.0, "cls": 2.0}, learning_rates=[0.01])
    history.append("validation", 1, metrics={"map": 0.3, "map_50": 0.5, "map_small": -1.0})
    history.append("train", 2, losses={"total": 1.0, "cls": 0.5}, learning_rates=[0.005])
    figure = plot_loss_history(history.path, output_path=tmp_path / "curves.png")
    try:
        titles = {axis.get_title() for axis in figure.axes if axis.get_visible()}
        assert {"total", "cls", "Validation metrics", "Learning rate"} <= titles
        metrics = next(axis for axis in figure.axes if axis.get_title() == "Validation metrics")
        assert {line.get_label() for line in metrics.lines} == {"map", "map_50"}
        assert (tmp_path / "curves.png").stat().st_size > 0
    finally:
        plt.close(figure)


def test_history_resume_discards_future_and_incomplete_validation(tmp_path):
    path = tmp_path / "history.jsonl"
    history = TrainingHistory(path)
    history.prepare(0)
    for step in (1, 2, 3):
        history.append("train", step, losses={"total": 1.0})
        history.append("validation", step, metrics={"map": 0.1})
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"event":')
    resumed = TrainingHistory(path)
    resumed.prepare(2, validation_pending=True)
    assert [(r["event"], r["global_step"]) for r in resumed.records] == [
        ("train", 1),
        ("validation", 1),
        ("train", 2),
    ]
    resumed.append("validation", 2, metrics={"map": 0.2})
    resumed.append("validation", 2, metrics={"map": 0.2})
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4


def test_training_writes_monitor_and_complete_validation_results(smoke_config, caplog):
    smoke_config.training.optimizer.name = "sgd"
    with caplog.at_level(logging.INFO):
        trainer = build_training(smoke_config)
        trainer.train()
    output = Path(smoke_config.output_dir)
    assert (output / "training_curves.png").stat().st_size > 0
    results = json.loads((output / "validation_metrics.json").read_text(encoding="utf-8"))
    assert results["global_step"] == 6
    assert "per_class" in results and "subgroups" in results
    assert "optimizer=SGD" in caplog.text
    assert "scheduler=WarmupCosineLR" in caplog.text
    assert "Train | iter=6" in caplog.text
    assert "Training complete" in caplog.text


def test_logging_setup_replaces_own_handlers(tmp_path, capsys):
    root = logging.getLogger()
    original_level = root.level
    original_handlers = list(root.handlers)
    try:
        first = configure_training_logging(tmp_path / "first")
        second = configure_training_logging(tmp_path / "second")
        logging.getLogger("monitor_test").info("one training message")
        assert "one training message" not in first.read_text(encoding="utf-8")
        assert second.read_text(encoding="utf-8").count("one training message") == 1
        assert capsys.readouterr().err.count("one training message") == 1
    finally:
        for handler in list(root.handlers):
            if handler not in original_handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(original_level)


@pytest.mark.parametrize("bad", [True, 1.5, 0, -1])
def test_trainer_rejects_invalid_iteration_targets(smoke_config, bad):
    with pytest.raises(ValueError, match="positive integer"):
        build_training(smoke_config).train(max_iterations=bad)
