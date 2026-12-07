"""Test FCOS weight loading and batched image inference with real files."""

from pathlib import Path

import pytest
import torch
from PIL import Image

from src.cli import evaluate as cli_evaluate
from src.cli import infer as cli_infer
from src.config import ExperimentConfig, save_experiment_config
from src.data.transform import ToTensor
from src.detectors import build_detector
from src.inference import DetectorPredictor
from src.models.backbones.resnet50 import ResNet50
from src.models.fcos import FCOS
from src.training.checkpointing import save_checkpoint, save_weights


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    """Keep small CPU tests fast and restore the previous thread count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def fcos_files(tmp_path_factory):
    """Save a local FCOS model and reference detections without downloading weights."""
    root = tmp_path_factory.mktemp("fcos_inference")
    config = ExperimentConfig.from_dict(
        {
            "device": "cpu",
            "model": {
                "architecture": "fcos",
                "variant": "resnet50_fpn",
                "pretrained": False,
                "pretrained_backbone": False,
                "min_size": 48,
                "max_size": 80,
                "detections_per_img": 10,
                "extra": {"topk_candidates": 20},
            },
        }
    )
    with torch.random.fork_rng():
        torch.manual_seed(29)
        model = build_detector(config.model)
    weights = save_weights(model, root / "weights.pth")
    checkpoint = save_checkpoint(
        model,
        torch.optim.SGD(model.parameters(), lr=0.001),
        root / "checkpoint.pth",
        global_step=0,
    )
    frames = [
        Image.new("RGB", size, color)
        for size, color in (
            ((80, 48), (180, 60, 30)),
            ((40, 64), (20, 100, 160)),
            ((65, 41), (80, 160, 30)),
        )
    ]
    reference = DetectorPredictor(model).predict_sequence(frames, score_thresh=0.0)
    batched_reference = []
    for chunk in (frames[:2], frames[2:]):
        batched_reference.extend(
            model.predict([ToTensor()(frame) for frame in chunk], score_thresh=0.0)
        )
    config_path = save_experiment_config(config, root / "config.yaml")
    return {
        "config": config.to_dict(),
        "config_path": config_path,
        "weights": weights,
        "checkpoint": checkpoint,
        "frames": frames,
        "reference": reference,
        "batched_reference": batched_reference,
    }


@pytest.mark.parametrize("weights_key", ["weights", "checkpoint"])
def test_loads_fcos_weights_or_checkpoint_without_pretrained_download(
    fcos_files, monkeypatch, weights_key
):
    config = ExperimentConfig.from_dict(fcos_files["config"])
    config.model.pretrained = True
    config.model.pretrained_backbone = True

    def refuse_download(*args, **kwargs):
        raise AssertionError("Inference with local weights must not load ImageNet weights")

    monkeypatch.setattr(ResNet50, "load_pretrained", refuse_download)
    predictor = DetectorPredictor.from_config(config, weights_path=fcos_files[weights_key])
    actual = predictor.predict_sequence(fcos_files["frames"], score_thresh=0.0)
    assert config.model.pretrained and config.model.pretrained_backbone
    assert not predictor.model.training
    for prediction, expected in zip(actual, fcos_files["reference"]):
        assert len(prediction.boxes) > 0
        for name, value in prediction.as_dict().items():
            torch.testing.assert_close(value, expected.as_dict()[name], rtol=0, atol=0)
        assert prediction.boxes.device.type == "cpu"
        assert not prediction.boxes.requires_grad


def test_fcos_evaluation_restores_checkpoint_without_pretrained_download(
    fcos_files, tmp_path, monkeypatch
):
    def refuse_download(*args, **kwargs):
        raise AssertionError("Evaluation with local weights must not load ImageNet weights")

    monkeypatch.setattr(ResNet50, "load_pretrained", refuse_download)
    assert (
        cli_evaluate.main(
            [
                "--config",
                str(fcos_files["config_path"]),
                "--weights",
                str(fcos_files["checkpoint"]),
                "--output",
                str(tmp_path / "metrics.json"),
                "--override",
                "model.pretrained=true",
                "--override",
                "model.pretrained_backbone=true",
                "--override",
                "data.dataset=dummy",
                "--override",
                "data.image_size=[64, 64]",
                "--override",
                "data.num_val_samples=2",
                "--override",
                "loader.num_workers=0",
            ]
        )
        == 0
    )
    assert (tmp_path / "metrics.json").is_file()


def test_batched_sequence_preserves_order_and_original_coordinates(fcos_files):
    config = ExperimentConfig.from_dict(fcos_files["config"])
    predictor = DetectorPredictor.from_config(config, weights_path=fcos_files["weights"])
    predictions = predictor.predict_sequence(fcos_files["frames"], batch_size=2, score_thresh=0.0)
    assert len(predictions) == 3
    for frame, prediction, expected in zip(
        fcos_files["frames"], predictions, fcos_files["batched_reference"]
    ):
        width, height = frame.size
        torch.testing.assert_close(prediction.boxes, expected.boxes)
        torch.testing.assert_close(prediction.scores, expected.scores)
        torch.testing.assert_close(prediction.labels, expected.labels)
        assert (prediction.boxes[:, 0::2] <= width).all()
        assert (prediction.boxes[:, 1::2] <= height).all()


def test_folder_cli_reads_and_predicts_one_batch_at_a_time(fcos_files, tmp_path, monkeypatch):
    source = tmp_path / "frames"
    source.mkdir()
    colors = [(index * 20, 30, 90) for index in range(5)]
    for index in (4, 0, 3, 1, 2):
        Image.new("RGB", (80, 48), colors[index]).save(source / f"img{index:05d}.png")
    (source / "notes.txt").write_text("Not an image", encoding="utf-8")
    opened, reads_at_forward, batches = [], [], []
    original_open, original_forward = Image.open, FCOS.forward

    def record_open(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).parent == source:
            opened.append(Path(path).name)
        return original_open(path, *args, **kwargs)

    def record_forward(model, images):
        reads_at_forward.append(len(opened))
        batches.append(len(images))
        return original_forward(model, images)

    monkeypatch.setattr(Image, "open", record_open)
    monkeypatch.setattr(FCOS, "forward", record_forward)
    output = tmp_path / "predictions"
    assert (
        cli_infer.main(
            [
                "--config",
                str(fcos_files["config_path"]),
                "--weights",
                str(fcos_files["weights"]),
                "--input",
                str(source),
                "--output",
                str(output),
                "--batch-size",
                "2",
                "--score-thresh",
                "1.0",
            ]
        )
        == 0
    )
    assert opened == [f"img{index:05d}.png" for index in range(5)]
    assert batches == [2, 2, 1]
    assert reads_at_forward == [2, 4, 5]
    assert len(list(output.glob("*.png"))) == 5
    for index, color in enumerate(colors):
        with original_open(output / f"img{index:05d}.png") as image:
            assert image.size == (80, 48)
            assert image.getpixel((0, 0)) == color


def test_single_image_cli_loads_checkpoint_and_draws_predictions(fcos_files, tmp_path):
    source, output = tmp_path / "image.png", tmp_path / "annotated.png"
    frame = fcos_files["frames"][0]
    frame.save(source)
    original = source.read_bytes()
    assert (
        cli_infer.main(
            [
                "--config",
                str(fcos_files["config_path"]),
                "--weights",
                str(fcos_files["checkpoint"]),
                "--input",
                str(source),
                "--output",
                str(output),
                "--score-thresh",
                "0.0",
            ]
        )
        == 0
    )
    with Image.open(output) as annotated:
        assert annotated.size == frame.size
        assert annotated.tobytes() != frame.tobytes()
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "option,value",
    [
        ("--batch-size", "0"),
        ("--batch-size", "-1"),
        ("--score-thresh", "nan"),
        ("--score-thresh", "1.1"),
    ],
)
def test_cli_rejects_invalid_options_before_loading_model(option, value, tmp_path):
    with pytest.raises(SystemExit) as error:
        cli_infer.main(
            [
                "--config",
                "not-loaded.yaml",
                "--input",
                "not-loaded.png",
                "--output",
                str(tmp_path / "result.png"),
                option,
                value,
            ]
        )
    assert error.value.code == 2


@pytest.mark.parametrize("batch_size", [True, 1.5, 0, -1])
def test_sequence_requires_a_positive_integer_batch_size(fcos_files, batch_size):
    predictor = DetectorPredictor.from_config(
        ExperimentConfig.from_dict(fcos_files["config"]),
        weights_path=fcos_files["weights"],
    )
    with pytest.raises(ValueError, match="batch_size"):
        predictor.predict_sequence([], batch_size=batch_size)


def test_cli_does_not_overwrite_input_images(fcos_files, tmp_path):
    image = tmp_path / "original.png"
    Image.new("RGB", (80, 48), "red").save(image)
    original = image.read_bytes()
    with pytest.raises(ValueError, match="different"):
        cli_infer.main(
            [
                "--config",
                str(fcos_files["config_path"]),
                "--input",
                str(image),
                "--output",
                str(image),
            ]
        )
    assert image.read_bytes() == original
