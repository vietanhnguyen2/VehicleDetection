"""Check image transforms and matching detection targets."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image


def test_to_tensor_matches_rgb_pixels_and_accepts_existing_float_tensor() -> None:
    from src.data.transform import ToTensor

    pixels = np.array([[[255, 128, 0], [0, 64, 255]]], dtype=np.uint8)
    target = {"labels": torch.tensor([2])}
    image, result = ToTensor()(Image.fromarray(pixels), target)
    assert image.dtype == torch.float32
    assert image.shape == (3, 1, 2)
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([1, 128 / 255, 0]))
    assert result is target
    torch.testing.assert_close(ToTensor()(image), image)


def test_compose_converts_then_normalizes_without_mutating_input() -> None:
    from src.data.transform import Compose, Normalize, ToTensor

    source = Image.new("RGB", (3, 2), color=(255, 0, 0))
    transform = Compose([ToTensor(), Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.25, 1))])
    image, target = transform(source, {"image_id": 1})
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([1, -2, -0.5]))
    assert target == {"image_id": 1}
    assert source.getpixel((0, 0)) == (255, 0, 0)
    assert Compose([])(image) is image


def test_normalize_is_once_per_channel_and_keeps_input() -> None:
    from src.data.transform import Normalize

    image = torch.ones(3, 2, 4)
    result = Normalize()(image)
    expected = torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225])
    torch.testing.assert_close(result[:, 0, 0], expected)
    assert torch.equal(image, torch.ones_like(image))
    assert result.dtype == image.dtype and result.device == image.device


@pytest.mark.parametrize("empty", [False, True])
def test_resize_scales_boxes_and_ignore_without_changing_raw_metadata(empty: bool) -> None:
    from src.data.transform import Resize

    image = torch.full((3, 10, 20), 0.5)
    boxes = torch.zeros(0, 4) if empty else torch.tensor([[2., 1., 10., 8.]])
    target = {
        "boxes": boxes,
        "ignored_regions": torch.tensor([[0., 2., 4., 10.]]),
        "boxes_xywh_original": boxes.clone(),
        "labels": torch.tensor([] if empty else [3], dtype=torch.int64),
        "original_size": (10, 20),
    }
    resized, result = Resize(min_size=20, max_size=30)(image, target)
    assert resized.shape == (3, 15, 30)
    assert torch.all(resized == 0.5)
    torch.testing.assert_close(result["ignored_regions"], torch.tensor([[0., 3., 6., 15.]]))
    if empty:
        assert result["boxes"].shape == (0, 4)
    else:
        torch.testing.assert_close(result["boxes"], torch.tensor([[3., 1.5, 15., 12.]]))
    torch.testing.assert_close(result["boxes_xywh_original"], boxes)
    torch.testing.assert_close(target["boxes"], boxes)
    torch.testing.assert_close(target["ignored_regions"], torch.tensor([[0., 2., 4., 10.]]))
    assert result["original_size"] == (10, 20)
    assert result["labels"] is target["labels"]


def test_resize_uses_rounded_dimensions_for_box_coordinates() -> None:
    from src.data.transform import Resize

    image, target = Resize(min_size=8, max_size=12)(
        torch.zeros(3, 5, 7), {"boxes": torch.tensor([[0., 0., 7., 5.]])},
    )
    assert image.shape == (3, 8, 11)
    torch.testing.assert_close(target["boxes"], torch.tensor([[0., 0., 11., 8.]]))
    assert Resize(min_size=8, max_size=12)(image).shape == image.shape


@pytest.mark.parametrize("min_size,max_size", [(0, 10), (20, 10), (True, 10)])
def test_resize_rejects_invalid_sizes(min_size, max_size) -> None:
    from src.data.transform import Resize

    with pytest.raises(ValueError):
        Resize(min_size=min_size, max_size=max_size)


@pytest.mark.parametrize("empty", [False, True])
def test_horizontal_flip_moves_boxes_and_ignore_but_keeps_raw_metadata(empty: bool) -> None:
    from src.data.transform import RandomHorizontalFlip

    image = torch.arange(3 * 4 * 10, dtype=torch.float32).reshape(3, 4, 10) / 120
    boxes = torch.zeros(0, 4) if empty else torch.tensor([[1., 1., 4., 3.]])
    target = {
        "boxes": boxes,
        "ignored_regions": torch.tensor([[0., 0., 2., 4.]]),
        "boxes_xywh_original": boxes.clone(),
        "track_ids": torch.tensor([] if empty else [7], dtype=torch.int64),
        "original_size": (4, 10),
    }
    result, flipped = RandomHorizontalFlip(p=1)(image, target)
    torch.testing.assert_close(result, image.flip(-1))
    torch.testing.assert_close(flipped["ignored_regions"], torch.tensor([[8., 0., 10., 4.]]))
    torch.testing.assert_close(flipped["boxes_xywh_original"], boxes)
    if empty:
        assert flipped["boxes"].shape == (0, 4)
    else:
        torch.testing.assert_close(flipped["boxes"], torch.tensor([[6., 1., 9., 3.]]))
        assert flipped["track_ids"].tolist() == [7]
    torch.testing.assert_close(target["ignored_regions"], torch.tensor([[0., 0., 2., 4.]]))
    torch.testing.assert_close(target["boxes"], boxes)


def test_disabled_flip_does_not_change_image_or_random_state() -> None:
    from src.data.transform import RandomHorizontalFlip

    image = torch.zeros(3, 2, 2)
    rng = torch.get_rng_state()
    assert RandomHorizontalFlip(p=0)(image) is image
    assert torch.equal(rng, torch.get_rng_state())


def test_random_flip_uses_probability_and_repeats_with_the_same_seed() -> None:
    from src.data.transform import RandomHorizontalFlip

    image = torch.tensor([[[0., 1.]]] * 3)
    transform = RandomHorizontalFlip(p=0.5)
    with torch.random.fork_rng():
        torch.manual_seed(19)
        first = [torch.equal(transform(image), image.flip(-1)) for _ in range(100)]
        torch.manual_seed(19)
        second = [torch.equal(transform(image), image.flip(-1)) for _ in range(100)]
    assert first == second
    assert 20 < sum(first) < 80


def test_color_jitter_changes_pixels_reproducibly_without_changing_targets() -> None:
    from src.data.transform import ColorJitter

    image = torch.full((3, 4, 4), 0.4)
    target = {"boxes": torch.tensor([[0., 0., 2., 2.]])}
    transform = ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        first, result = transform(image, target)
        torch.manual_seed(17)
        second = transform(image)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, image)
    assert 0 <= first.min() <= first.max() <= 1
    assert result is target
    torch.testing.assert_close(image, torch.full((3, 4, 4), 0.4))


@pytest.mark.parametrize("kind,kwargs", [
    ("flip", {"p": -0.1}),
    ("flip", {"p": float("nan")}),
    ("normalize", {"std": (0.1, 0, 0.2)}),
    ("normalize", {"mean": (0.5,)}),
    ("normalize", {"mean": (0.5, float("nan"), 0.5)}),
])
def test_transform_rejects_invalid_settings(kind: str, kwargs: dict) -> None:
    from src.data.transform import Normalize, RandomHorizontalFlip

    transform = RandomHorizontalFlip if kind == "flip" else Normalize
    with pytest.raises(ValueError):
        transform(**kwargs)


def test_detr_preparation_normalizes_once_before_zero_padding() -> None:
    from src.config import ModelConfig
    from src.detectors.local.detr_common import build_detr_preprocess, prepare_detr_batch

    preprocess = build_detr_preprocess(ModelConfig(architecture="detr", min_size=2, max_size=3))
    values, mask, sizes = prepare_detr_batch([torch.ones(3, 2, 3)], preprocess, torch.device("cpu"))
    expected = torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225])
    torch.testing.assert_close(values[0, :, 0, 0], expected)
    assert torch.count_nonzero(values[:, :, 2:, :]) == 0
    assert mask.sum() == 6
    assert sizes == [(2, 3)]


def test_gaussian_blur_softens_pixels_without_changing_targets() -> None:
    from src.data.transform import GaussianBlur

    image = torch.zeros(3, 7, 7)
    image[:, 3, 3] = 1
    target = {"boxes": torch.tensor([[1., 1., 5., 5.]]), "labels": torch.tensor([2])}
    result, labels = GaussianBlur(kernel_size=3, sigma=(1., 1.), p=1)(image, target)
    assert result.shape == image.shape
    assert 0 < result[0, 3, 3] < 1
    assert result[0, 3, 2] > 0
    assert labels is target
    assert image[0, 3, 3] == 1 and image[0, 3, 2] == 0


def test_grayscale_keeps_three_channels_and_target_coordinates() -> None:
    from src.data.transform import RandomGrayscale

    image = torch.zeros(3, 4, 5)
    image[0] = 1
    target = {"boxes": torch.tensor([[1., 1., 4., 3.]]), "track_ids": torch.tensor([7])}
    result, labels = RandomGrayscale(p=1)(image, target)
    torch.testing.assert_close(result, torch.full_like(image, 0.2989))
    assert labels is target
    torch.testing.assert_close(target["boxes"], torch.tensor([[1., 1., 4., 3.]]))
    assert image[0, 0, 0] == 1 and image[1, 0, 0] == 0


@pytest.mark.parametrize("kind", ["jitter", "blur", "grayscale"])
def test_disabled_appearance_augment_preserves_pixels_labels_and_random_state(kind: str) -> None:
    from src.data.transform import ColorJitter, GaussianBlur, RandomGrayscale

    transforms = {
        "jitter": ColorJitter(brightness=0.5, p=0),
        "blur": GaussianBlur(p=0),
        "grayscale": RandomGrayscale(p=0),
    }
    image = torch.ones(3, 5, 5)
    target = {"labels": torch.tensor([1])}
    rng = torch.get_rng_state()
    result, labels = transforms[kind](image, target)
    assert result is image and labels is target
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("kind", ["jitter", "blur", "grayscale"])
def test_appearance_augment_rejects_invalid_probability(kind: str) -> None:
    from src.data.transform import ColorJitter, GaussianBlur, RandomGrayscale

    transforms = {"jitter": ColorJitter, "blur": GaussianBlur, "grayscale": RandomGrayscale}
    with pytest.raises(ValueError):
        transforms[kind](p=1.1)
