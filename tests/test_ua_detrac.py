"""Read real UA-DETRAC XML/JPEG fixtures through the public dataset interface."""

from __future__ import annotations

import json
import subprocess
import sys
from math import isfinite
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data import validate_images, validate_targets


def _write_sequence(
    root: Path,
    *,
    split: str = "train",
    video: str = "MVI_20011",
    frames: str | None = None,
    ignored: str = "",
) -> Path:
    """Create actual XML/JPEG files in the documented Kaggle directory layout."""
    image_dir = root / "DETRAC-Images" / "DETRAC-Images" / video
    xml_folder = f"DETRAC-{split.title()}-Annotations-XML"
    xml_dir = root / xml_folder / xml_folder
    image_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    for number in (1, 2, 11):
        Image.new("RGB", (80, 48), (240, 20, 10)).save(image_dir / f"img{number:05d}.jpg")
    if frames is None:
        frames = _frame(11) + _frame(1)
    xml_path = xml_dir / f"{video}.xml"
    xml_path.write_text(
        f'<sequence name="{video}">'
        '<sequence_attribute camera_state="unstable" sence_weather="sunny"/>'
        f"<ignored_region>{ignored}</ignored_region>{frames}</sequence>",
        encoding="utf-8",
    )
    return xml_path


def _object(
    *,
    track_id: int = 7,
    label: str = "car",
    box: str = 'left="2.5" top="3.25" width="20" height="10"',
    occlusions: str = "",
    truncation: str = "0.1",
) -> str:
    return (
        f'<target id="{track_id}"><box {box}/>'
        f'<attribute vehicle_type="{label}" orientation="18.488" speed="6.859" '
        f'trajectory_length="5" truncation_ratio="{truncation}"/>'
        f"<occlusion>{occlusions}</occlusion></target>"
    )


def _frame(number: int, objects: str | None = None, *, density: int = 1) -> str:
    objects = _object() if objects is None else objects
    return f'<frame num="{number}" density="{density}"><target_list>{objects}</target_list></frame>'


def test_reads_xml_frames_as_canonical_rgb_samples(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path)
    dataset = UADetracDataset(tmp_path)

    # XML order is 11, 1; JPEG 2 exists without XML and must not become a negative example.
    assert len(dataset) == 2
    image, target = dataset[0]
    _, later_target = dataset[1]
    validate_images([image])
    validate_targets([target], num_classes=4)
    assert image.shape == (3, 48, 80)
    assert image.dtype == torch.float32
    assert 0 <= image.min() <= image.max() <= 1
    assert float(image[0].mean()) > float(image[2].mean())  # RGB, not BGR
    assert target["boxes"].tolist() == [[2.5, 3.25, 22.5, 13.25]]
    assert target["labels"].tolist() == [0]
    assert target["original_size"] == (48, 80)
    assert target["video_id"] == "MVI_20011"
    assert target["frame_num"] == 1
    assert later_target["frame_num"] == 11
    assert target["image_id"] != later_target["image_id"]


def test_selects_xml_split_and_requested_videos(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, video="MVI_20011")
    _write_sequence(tmp_path, video="MVI_20012")
    _write_sequence(tmp_path, split="test", video="MVI_39031")
    train = UADetracDataset(tmp_path, video_ids=["MVI_20012"])
    test = UADetracDataset(tmp_path, split="test")

    assert len(train) == 2
    assert train[0][1]["video_id"] == "MVI_20012"
    assert test[0][1]["video_id"] == "MVI_39031"


def test_clips_boxes_and_keeps_original_metadata_aligned(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    objects = (
        _object(box='left="-2" top="4" width="10" height="12"', truncation="0.8")
        + _object(track_id=8, label="bus", box='left="70" top="40" width="20" height="20"')
        + _object(track_id=9, label="van", box='left="100" top="4" width="10" height="10"')
    )
    _write_sequence(
        tmp_path,
        frames=_frame(1, objects, density=3),
        ignored='<box left="70" top="0" width="15" height="10"/>',
    )
    dataset = UADetracDataset(tmp_path, class_names=("van", "car", "bus", "others"))
    image, target = dataset[0]

    assert target["boxes"].tolist() == [[0, 4, 8, 16], [70, 40, 80, 48]]
    assert target["boxes_xywh_original"].tolist() == [[-2, 4, 10, 12], [70, 40, 20, 20]]
    assert target["labels"].tolist() == [1, 2]
    assert target["track_ids"].tolist() == [7, 8]
    assert target["truncation_ratio"].tolist() == pytest.approx([0.8, 0.1])
    assert target["speed"].tolist() == pytest.approx([6.859, 6.859])
    assert target["orientation"].tolist() == pytest.approx([18.488, 18.488])
    assert target["trajectory_length"].tolist() == [5, 5]
    assert target["density"] == 3  # Original XML count, before clipping removes a box.
    assert target["sequence_attributes"] == {"camera_state": "unstable", "sence_weather": "sunny"}
    assert target["ignored_regions"].tolist() == [[70, 0, 80, 10]]
    assert target["ignored_regions_xywh_original"].tolist() == [[70, 0, 15, 10]]
    assert len(target["occlusion_ratio"]) == len(target["occlusions"]) == 2
    assert float(image[0, 2, 75]) > 0.8  # Dataset keeps original pixels; masking belongs to unit 2.
    validate_targets([target], num_classes=4)

    target["boxes"].zero_()
    target["sequence_attributes"]["sence_weather"] = "changed"
    assert dataset[0][1]["boxes"][0].tolist() == [0, 4, 8, 16]
    assert dataset[0][1]["sequence_attributes"]["sence_weather"] == "sunny"


def _region(left: int, width: int, status: int) -> str:
    return (
        f'<region_overlap left="{left}" top="10" width="{width}" height="10" '
        f'occlusion_id="12" occlusion_status="{status}"/>'
    )


@pytest.mark.parametrize(
    ("overlaps", "ratio", "source"),
    [
        ("", 0.0, "none"),
        (_region(10, 10, 0) + _region(15, 5, 0), 0.5, "vehicle"),
        (_region(10, 10, -1), 0.5, "background"),
        (_region(10, 20, 1), 0.0, "none"),
        (_region(10, 10, 0) + _region(15, 10, -1), 0.75, "both"),
    ],
)
def test_occlusion_uses_union_of_status_zero_and_minus_one(
    tmp_path: Path, overlaps: str, ratio: float, source: str
) -> None:
    from src.data.ua_detrac import UADetracDataset

    obj = _object(box='left="10" top="10" width="20" height="10"', occlusions=overlaps)
    _write_sequence(tmp_path, frames=_frame(1, obj))
    _, target = UADetracDataset(tmp_path)[0]

    assert float(target["occlusion_ratio"][0]) == pytest.approx(ratio)
    assert target["occlusion_source"] == [source]
    if overlaps:
        raw = target["occlusions"][0][0]
        assert raw["bbox_xywh"] == [10, 10, 10 if source != "none" else 20, 10]
        assert raw["occlusion_id"] == 12
        assert raw["occlusion_status"] in {-1, 0, 1}


def test_empty_xml_frame_produces_valid_empty_targets(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1, "", density=0))
    _, target = UADetracDataset(tmp_path)[0]

    validate_targets([target], num_classes=4)
    assert target["boxes"].shape == (0, 4)
    assert target["boxes_xywh_original"].shape == (0, 4)
    assert target["labels"].shape == target["track_ids"].shape == (0,)
    assert target["ignored_regions"].shape == (0, 4)
    assert target["occlusion_ratio"].shape == (0,)
    assert target["occlusion_source"] == target["occlusions"] == []


@pytest.mark.parametrize(
    "box",
    [
        'left="nan" top="0" width="10" height="10"',
        'left="0" top="0" width="0" height="10"',
        'left="0" top="0" width="10" height="-1"',
    ],
)
def test_rejects_invalid_source_box_geometry(tmp_path: Path, box: str) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1, _object(box=box)))
    with pytest.raises(ValueError, match="box"):
        UADetracDataset(tmp_path)


@pytest.mark.parametrize("video_ids", [["MVI_missing"], ["MVI_20011", "MVI_20011"], []])
def test_rejects_missing_duplicate_or_empty_video_selection(tmp_path: Path, video_ids: list[str]) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path)
    with pytest.raises(ValueError, match="video"):
        UADetracDataset(tmp_path, video_ids=video_ids)


def test_rejects_unknown_vehicle_type_with_xml_context(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1, _object(label="truck")))
    with pytest.raises(ValueError, match="MVI_20011.*truck"):
        UADetracDataset(tmp_path)


def test_rejects_sequence_name_that_does_not_match_xml_filename(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    path = _write_sequence(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace('name="MVI_20011"', 'name="MVI_wrong"'))
    with pytest.raises(ValueError, match="sequence"):
        UADetracDataset(tmp_path)


def test_rejects_duplicate_frame_numbers(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1) + _frame(1))
    with pytest.raises(ValueError, match="frame"):
        UADetracDataset(tmp_path)


@pytest.mark.parametrize(("stride", "frame_numbers"), [(1, [1, 2, 11]), (10, [1, 11]), (3, [1])])
def test_stride_samples_original_frame_numbers(tmp_path: Path, stride: int, frame_numbers: list[int]) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(11) + _frame(2) + _frame(1))
    dataset = UADetracDataset(tmp_path, stride=stride)
    assert [dataset[idx][1]["frame_num"] for idx in range(len(dataset))] == frame_numbers


def test_training_masks_ignore_union_and_filters_all_target_fields(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    objects = (
        _object(box='left="10" top="10" width="20" height="10"')
        + _object(track_id=8, label="bus", box='left="15" top="10" width="20" height="10"')
    )
    ignored = '<box left="10" top="10" width="10" height="10"/>' * 2
    _write_sequence(tmp_path, frames=_frame(1, objects, density=2), ignored=ignored)

    image, target = UADetracDataset(tmp_path, mask_ignored=True)[0]
    assert torch.all(image[:, 10:20, 10:20] == 0.5)
    assert float(image[0, 0, 0]) > 0.8
    # Exactly 50% coverage drops the first target; duplicate ignore regions must not double-count.
    assert target["boxes"].tolist() == [[15, 10, 35, 20]]
    assert target["labels"].tolist() == [1]
    assert target["track_ids"].tolist() == [8]
    assert target["boxes_xywh_original"].tolist() == [[15, 10, 20, 10]]
    assert target["occlusion_source"] == ["none"]
    assert len(target["occlusions"]) == len(target["truncation_ratio"]) == 1

    original, raw_target = UADetracDataset(tmp_path)[0]
    assert float(original[0, 12, 12]) > 0.8
    assert raw_target["track_ids"].tolist() == [7, 8]


def test_training_can_return_empty_targets_after_ignore_filter(tmp_path: Path) -> None:
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1), ignored='<box left="0" top="0" width="80" height="48"/>')
    image, target = UADetracDataset(tmp_path, mask_ignored=True)[0]
    validate_targets([target], num_classes=4)
    assert target["boxes"].shape == (0, 4)
    assert target["track_ids"].shape == target["occlusion_ratio"].shape == (0,)
    assert target["occlusions"] == target["occlusion_source"] == []
    assert torch.all(image == 0.5)


@pytest.fixture
def ua_config(tmp_path: Path):
    from src.config import ExperimentConfig

    objects = (
        _object(box='left="10" top="10" width="20" height="10"')
        + _object(track_id=8, label="bus", box='left="15" top="10" width="20" height="10"')
    )
    frames = "".join(_frame(number, objects, density=2) for number in (11, 2, 1))
    for video in ("MVI_20011", "MVI_20012", "MVI_39781", "MVI_39031"):
        _write_sequence(
            tmp_path,
            video=video,
            split="test" if video == "MVI_39031" else "train",
            frames=frames,
            ignored='<box left="10" top="10" width="10" height="10"/>',
        )
    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps({
            "scene_groups": {"G01": ["MVI_20011", "MVI_20012"], "G02": ["MVI_39781"]},
            "val_groups": ["G02"],
            "classes": ["car", "bus", "van", "others"],
        }),
        encoding="utf-8",
    )
    return ExperimentConfig.from_dict({
        "device": "cpu",
        "output_dir": str(tmp_path / "run"),
        "model": {"architecture": "dummy", "pretrained": False},
        "data": {
            "dataset": "ua_detrac", "root": str(tmp_path), "split_config": str(split_file),
            "train_stride": 10, "val_stride": 1, "test_stride": 1,
        },
        "loader": {"train_batch_size": 2, "eval_batch_size": 2, "shuffle_train": False},
        "training": {"amp_enabled": False},
        "evaluation": {"backend": "simple"},
    })


@pytest.mark.parametrize("flatten_layout", [False, True])
def test_registry_builds_scene_disjoint_loaders_with_configured_sampling(
    ua_config, flatten_layout: bool,
) -> None:
    from src.data import ResumableBatchSampler, build_dataloaders

    if flatten_layout:
        for name in ("DETRAC-Images", "DETRAC-Train-Annotations-XML", "DETRAC-Test-Annotations-XML"):
            directory = Path(ua_config.data.root) / name
            nested = directory / name
            for entry in nested.iterdir():
                entry.rename(directory / entry.name)
            nested.rmdir()

    bundle = build_dataloaders(ua_config)
    assert set(bundle.train.dataset.video_ids) == {"MVI_20011", "MVI_20012"}
    assert bundle.val.dataset.video_ids == ("MVI_39781",)
    assert bundle.test.dataset.video_ids == ("MVI_39031",)
    assert len(bundle.train.dataset) == 4
    assert len(bundle.val.dataset) == len(bundle.test.dataset) == 3
    assert isinstance(bundle.train.batch_sampler, ResumableBatchSampler)

    train_images, train_targets = next(iter(bundle.train))
    assert len(train_images) == 2
    assert [target["frame_num"] for target in train_targets] == [1, 11]
    assert train_targets[0]["labels"].tolist() == [1]
    assert torch.all(train_images[0][:, 10:20, 10:20] == 0.5)
    validate_targets(train_targets, num_classes=4)
    for loader in (bundle.val, bundle.test):
        batches = list(loader)
        assert [len(images) for images, _ in batches] == [2, 1]  # No dropped evaluation frames.
        image, target = batches[0][0][0], batches[0][1][0]
        assert float(image[0, 12, 12]) > 0.8
        assert target["labels"].tolist() == [0, 1]
        assert [target["frame_num"] for _, targets in batches for target in targets] == [1, 2, 11]


def test_loader_honors_disabled_training_mask(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.data.mask_ignored_on_train = False
    images, targets = next(iter(build_dataloaders(ua_config).train))
    assert float(images[0][0, 12, 12]) > 0.8
    assert targets[0]["labels"].tolist() == [0, 1]


def test_nonresumable_training_shuffle_is_seeded(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.loader.resumable = False
    ua_config.loader.shuffle_train = True
    first = build_dataloaders(ua_config).train
    second = build_dataloaders(ua_config).train
    order = [(target["video_id"], target["frame_num"]) for _, targets in first for target in targets]
    again = [(target["video_id"], target["frame_num"]) for _, targets in second for target in targets]
    assert order == again
    assert set(order) == {(video, number) for video in ("MVI_20011", "MVI_20012") for number in (1, 11)}


def test_ua_loader_resumes_from_the_last_completed_batch(ua_config) -> None:
    from src.data import build_dataloaders

    loader = build_dataloaders(ua_config).train
    iterator = iter(loader)
    next(iterator)
    loader.batch_sampler.mark_batch_complete()
    state = loader.batch_sampler.state_dict()
    _, expected = next(iterator)

    restored = build_dataloaders(ua_config).train
    restored.batch_sampler.load_state_dict(state)
    _, actual = next(iter(restored))
    assert [(target["video_id"], target["frame_num"]) for target in actual] == [
        (target["video_id"], target["frame_num"]) for target in expected
    ]


@pytest.mark.parametrize("problem", ["duplicate_scene", "unknown_val", "unlisted_train", "class_order", "test_leak"])
def test_split_manifest_rejects_inconsistent_data(ua_config, problem: str) -> None:
    from src.data import build_dataloaders

    path = Path(ua_config.data.split_config)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if problem == "duplicate_scene":
        manifest["scene_groups"]["G02"].append("MVI_20011")
    elif problem == "unknown_val":
        manifest["val_groups"] = ["G_missing"]
    elif problem == "unlisted_train":
        _write_sequence(Path(ua_config.data.root), video="MVI_20032")
    elif problem == "class_order":
        manifest["classes"] = ["bus", "car", "van", "others"]
    else:
        _write_sequence(Path(ua_config.data.root), video="MVI_20011", split="test")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        build_dataloaders(ua_config)


def test_rejects_training_loader_that_would_drop_all_batches(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.loader.drop_last_train = True
    ua_config.loader.train_batch_size = 8
    with pytest.raises(ValueError, match="training batches"):
        build_dataloaders(ua_config)


def test_real_xml_batches_train_and_evaluate_through_shared_interfaces(ua_config) -> None:
    from src.evaluation import evaluate_detector
    from src.training import build_training

    trainer = build_training(ua_config)
    losses = trainer.train_one_step()
    assert trainer.global_step == 1
    assert losses is not None and isfinite(losses["total"])
    metrics = evaluate_detector(trainer.model, trainer.val_loader, trainer.evaluator, device="cpu", verbose=False)
    assert metrics["num_images"] == 3
    assert 0 <= metrics["map"] <= 1


def test_local_fcos_trains_and_validates_with_ua_detrac_samples(ua_config) -> None:
    from src.config import ModelConfig
    from src.evaluation import evaluate_detector
    from src.training import build_training

    ua_config.model = ModelConfig(
        architecture="fcos", variant="resnet50_fpn", pretrained=False,
        pretrained_backbone=False, min_size=48, max_size=80, score_thresh=1.0,
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer = build_training(ua_config)
        losses = trainer.train_one_step()
        assert losses is not None and isfinite(losses["total"])
        assert losses["classification"] > 0 and losses["regression"] > 0
        assert trainer.global_step == 1
        metrics = evaluate_detector(
            trainer.model, trainer.val_loader, trainer.evaluator, device="cpu", verbose=False,
        )
        assert metrics["num_images"] == 3
        assert 0 <= metrics["map"] <= 1
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("masked", [False, True])
def test_preview_draws_boxes_and_train_masking(tmp_path: Path, masked: bool) -> None:
    from scripts.preview_ua_detrac import main

    objects = _object(box='left="20" top="10" width="10" height="10"')
    objects += _object(track_id=8, label="bus", box='left="50" top="30" width="10" height="10"')
    _write_sequence(
        tmp_path,
        frames=_frame(1, objects),
        ignored='<box left="20" top="10" width="5" height="10"/>',
    )
    output = tmp_path / "preview"
    arguments = ["--root", str(tmp_path), "--output", str(output), "--count", "1"]
    if masked:
        arguments.append("--mask-ignored")

    assert main(arguments) == 0
    with Image.open(output / "MVI_20011_img00001.png") as preview:
        assert preview.size == (80, 48)
        assert preview.getpixel((50, 35)) == (0, 200, 255)  # Bus box.
        assert preview.getpixel((20, 15)) == (255, 255, 0)  # Ignore border.
        if masked:
            assert preview.getpixel((22, 15)) == (128, 128, 128)
            with Image.open(tmp_path / "DETRAC-Images/DETRAC-Images/MVI_20011/img00001.jpg") as source:
                assert preview.getpixel((30, 15)) == source.getpixel((30, 15))
        else:
            assert preview.getpixel((30, 15)) == (0, 255, 0)  # Car kept without masking.


def test_preview_selects_video_split_stride_and_limits_count(tmp_path: Path) -> None:
    from scripts.preview_ua_detrac import main

    _write_sequence(tmp_path, split="test", video="MVI_39031")
    _write_sequence(
        tmp_path,
        split="test",
        video="MVI_39032",
        frames=_frame(1) + _frame(2) + _frame(11),
    )
    output = tmp_path / "preview"
    arguments = [
        "--root", str(tmp_path),
        "--split", "test",
        "--video", "MVI_39032",
        "--stride", "10",
        "--count", "10",
        "--output", str(output),
    ]

    assert main(arguments) == 0
    assert sorted(path.name for path in output.glob("*.png")) == [
        "MVI_39032_img00001.png",
        "MVI_39032_img00011.png",
    ]


@pytest.mark.parametrize("arguments", [
    ["--count", "0"],
    ["--stride", "0"],
    ["--split", "test", "--mask-ignored"],
])
def test_preview_rejects_invalid_options(tmp_path: Path, arguments: list[str]) -> None:
    from scripts.preview_ua_detrac import main

    with pytest.raises(SystemExit) as error:
        main(["--root", str(tmp_path), *arguments])
    assert error.value.code == 2


def test_preview_reports_no_sampled_frames(tmp_path: Path) -> None:
    from scripts.preview_ua_detrac import main

    _write_sequence(tmp_path, frames="")
    with pytest.raises(SystemExit) as error:
        main(["--root", str(tmp_path)])
    assert error.value.code == 2


@pytest.mark.parametrize("objects", ["", _object()])
def test_preview_handles_empty_frames_and_all_boxes_ignored(tmp_path: Path, objects: str) -> None:
    from scripts.preview_ua_detrac import main

    _write_sequence(
        tmp_path,
        frames=_frame(1, objects, density=int(bool(objects))),
        ignored='<box left="0" top="0" width="80" height="48"/>',
    )
    output = tmp_path / "preview"
    assert main(["--root", str(tmp_path), "--output", str(output), "--mask-ignored"]) == 0
    with Image.open(output / "MVI_20011_img00001.png") as preview:
        assert preview.getpixel((40, 24)) == (128, 128, 128)


def test_preview_runs_as_a_command_line_module(tmp_path: Path) -> None:
    _write_sequence(tmp_path)
    output = tmp_path / "cli_preview"
    result = subprocess.run(
        [
            sys.executable, "-m", "scripts.preview_ua_detrac",
            "--root", str(tmp_path),
            "--video", "MVI_20011",
            "--count", "1",
            "--output", str(output),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert len(list(output.glob("*.png"))) == 1


def test_dataset_applies_augment_before_filling_ignore_gray(tmp_path: Path) -> None:
    from src.data.transform import ColorJitter, Compose, RandomHorizontalFlip
    from src.data.ua_detrac import UADetracDataset

    _write_sequence(tmp_path, frames=_frame(1), ignored='<box left="60" top="0" width="20" height="48"/>')
    dataset = UADetracDataset(
        tmp_path,
        mask_ignored=True,
        transforms=Compose([RandomHorizontalFlip(p=1), ColorJitter(brightness=0.3)]),
    )
    image, target = dataset[0]
    torch.testing.assert_close(target["boxes"], torch.tensor([[57.5, 3.25, 77.5, 13.25]]))
    torch.testing.assert_close(target["ignored_regions"], torch.tensor([[0., 0., 20., 48.]]))
    assert torch.all(image[:, :, :20] == 0.5)
    assert target["boxes_xywh_original"].tolist() == [[2.5, 3.25, 20, 10]]
    assert target["track_ids"].tolist() == [7]


def test_loader_augments_only_train_when_enabled(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.data.horizontal_flip_prob = 1.0
    bundle = build_dataloaders(ua_config)
    train_image, train_target = bundle.train.dataset[0]
    val_image, val_target = bundle.val.dataset[0]
    torch.testing.assert_close(train_target["boxes"], torch.tensor([[45., 10., 65., 20.]]))
    torch.testing.assert_close(train_target["ignored_regions"], torch.tensor([[60., 10., 70., 20.]]))
    assert torch.all(train_image[:, 10:20, 60:70] == 0.5)
    assert val_target["track_ids"].tolist() == [7, 8]
    assert val_target["boxes"].tolist() == [[10, 10, 30, 20], [15, 10, 35, 20]]
    assert float(val_image[0, 12, 12]) > 0.8
    assert bundle.test.dataset.transforms is None


def test_master_augment_switch_disables_all_configured_transforms(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.data.augment_enabled = False
    ua_config.data.horizontal_flip_prob = 1
    ua_config.data.brightness = 0.5
    ua_config.data.blur_prob = 1
    ua_config.data.grayscale_prob = 1
    dataset = build_dataloaders(ua_config).train.dataset
    rng = torch.get_rng_state()
    image, target = dataset[0]
    assert torch.equal(rng, torch.get_rng_state())
    assert target["boxes"].tolist() == [[15, 10, 35, 20]]
    assert float(image[0, 0, 0]) > 0.8 and float(image[1, 0, 0]) < 0.2
    assert torch.all(image[:, 10:20, 10:20] == 0.5)


def test_loader_applies_blur_and_grayscale_only_to_train_and_preserves_labels(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.data.blur_prob = 1
    ua_config.data.grayscale_prob = 1
    bundle = build_dataloaders(ua_config)
    image, target = bundle.train.dataset[0]
    torch.testing.assert_close(image[0], image[1])
    torch.testing.assert_close(image[1], image[2])
    assert torch.all(image[:, 10:20, 10:20] == 0.5)
    assert target["boxes"].tolist() == [[15, 10, 35, 20]]
    assert target["labels"].tolist() == [1] and target["track_ids"].tolist() == [8]
    for loader in (bundle.val, bundle.test):
        original, raw_target = loader.dataset[0]
        assert float(original[0, 0, 0]) > 0.8 and float(original[1, 0, 0]) < 0.2
        assert raw_target["track_ids"].tolist() == [7, 8]


def test_loader_can_disable_color_jitter_without_clearing_its_strength(ua_config) -> None:
    from src.data import build_dataloaders

    ua_config.data.color_jitter_prob = 0
    ua_config.data.brightness = 0.5
    image, _ = build_dataloaders(ua_config).train.dataset[0]
    with Image.open(Path(ua_config.data.root) / "DETRAC-Images/DETRAC-Images/MVI_20011/img00001.jpg") as source:
        expected = torch.tensor(source.getpixel((0, 0)), dtype=torch.float32) / 255
    torch.testing.assert_close(image[:, 0, 0], expected)
