"""Read-only audit of UA-DETRAC XML and JPEG headers."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

CLASSES = {"car", "bus", "van", "others"}
EXPECTED_SIZE = (960, 540)
# occlusion_status semantics, inferred from the data (see docs/dataset.md):
#   "1"  -> this target is in front and occludes vehicle `occlusion_id` (not occluded itself)
#   "0"  -> this target is occluded by vehicle `occlusion_id`
#   "-1" -> this target is occluded by background/scene (occlusion_id = 0)
OCCLUDED_BY = {"0": "vehicle", "-1": "background"}


def occlusion_ratio(box, regions):
    """Fraction of `box` covered by the union of `regions` (1 px raster)."""
    left, top, width, height = box
    cols, rows = max(1, int(np.ceil(width))), max(1, int(np.ceil(height)))
    mask = np.zeros((rows, cols), dtype=bool)
    for r_left, r_top, r_width, r_height in regions:
        x0 = int(max(0, np.floor(r_left - left)))
        x1 = int(min(cols, np.ceil(r_left + r_width - left)))
        y0 = int(max(0, np.floor(r_top - top)))
        y1 = int(min(rows, np.ceil(r_top + r_height - top)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return float(mask.mean())


def ignore_integral(regions, size):
    """Integral image of the union of ignore regions, as in the official toolkit."""
    width, height = size
    mask = np.zeros((height, width), dtype=np.int32)
    for left, top, r_width, r_height in regions:
        x0, y0 = max(0, int(round(left))), max(0, int(round(top)))
        x1, y1 = min(width, int(round(left + r_width)) + 1), min(height, int(round(top + r_height)) + 1)
        mask[y0:y1, x0:x1] = 1
    return np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def ignore_fraction(box, integral):
    """Fraction of `box` area inside the ignore union (official rule drops detections >= 0.5)."""
    height, width = integral.shape[0] - 1, integral.shape[1] - 1
    left, top, b_width, b_height = box
    x0, y0 = min(width, max(0, int(round(left)))), min(height, max(0, int(round(top))))
    x1, y1 = min(width, max(0, int(round(left + b_width)))), min(height, max(0, int(round(top + b_height))))
    inside = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return float(inside) / max(b_width * b_height, 1e-9)


def coordinates(element):
    return tuple(float(element.get(key)) for key in ("left", "top", "width", "height"))


def check_box(box, size, issues, kind):
    left, top, width, height = box
    if not all(map(isfinite, box)) or min(width, height) <= 0:
        issues[f"{kind}: invalid geometry"] += 1
        return False
    margins = (-left, -top, left + width - size[0], top + height - size[1])
    overflow = max(margins)
    if overflow > 1e-6:
        severity = "<=1px" if overflow <= 1.000001 else ">1px"
        issues[f"{kind}: outside image {severity}"] += 1
    if left + width <= 0 or top + height <= 0 or left >= size[0] or top >= size[1]:
        issues[f"{kind}: no intersection with image"] += 1
    return True


def audit(root, stride=10):
    """Summarize all XML frames and simulate train sampling from frame 1."""
    if stride < 1:
        raise ValueError("stride must be positive")
    root = Path(root)
    summaries = defaultdict(Counter)
    distributions = defaultdict(Counter)
    issues = defaultdict(Counter)
    samples = {}
    video_ids = defaultdict(set)
    image_root = root / "DETRAC-Images"
    if not image_root.is_dir():
        raise FileNotFoundError(image_root)

    for split in ("train", "test"):
        xml_dir = root / f"DETRAC-{split.title()}-Annotations-XML"
        paths = sorted(xml_dir.glob("*.xml"))
        if not paths:
            raise FileNotFoundError(f"No XML files found in {xml_dir}")
        summary, errors = summaries[split], issues[split]
        for path in paths:
            sequence = ElementTree.parse(path).getroot()
            video = path.stem
            video_ids[split].add(video)
            summary["videos"] += 1
            errors["sequence name mismatch"] += sequence.get("name") != video
            metadata = sequence.find("sequence_attribute")
            weather = metadata.get("sence_weather", "unknown")
            camera = metadata.get("camera_state", "unknown")
            distributions[split, "weather (videos)"][weather] += 1
            distributions[split, "camera state (videos)"][camera] += 1
            ignored = [coordinates(box) for box in sequence.findall("ignored_region/box")]
            summary["ignore regions"] += len(ignored)
            summary["videos with ignore"] += bool(ignored)
            directory = image_root / video
            image_sizes = {}
            for image in directory.glob("*.jpg"):
                try:
                    with Image.open(image) as opened:
                        image_sizes[image.name] = opened.size
                        errors["unexpected image resolution"] += opened.size != EXPECTED_SIZE
                except OSError:
                    image_sizes[image.name] = EXPECTED_SIZE
                    errors["unreadable image header"] += 1
            summary["JPEG files"] += len(image_sizes)
            seen_frames, track_ids = {}, set()
            for box in ignored:
                check_box(box, EXPECTED_SIZE, errors, "ignore")
            integral = ignore_integral(ignored, EXPECTED_SIZE)
            for frame in sequence.findall("frame"):
                number = int(frame.get("num"))
                filename = f"img{number:05d}.jpg"
                errors["duplicate XML frame"] += filename in seen_frames
                errors["XML frame without JPEG"] += filename not in image_sizes
                seen_frames[filename] = number
                size = image_sizes.get(filename, EXPECTED_SIZE)
                targets = frame.findall("target_list/target")
                summary["XML frames"] += 1
                summary["empty frames"] += not targets
                summary["boxes"] += len(targets)
                distributions[split, "vehicles/frame"][len(targets)] += 1
                errors["density mismatch"] += int(frame.get("density")) != len(targets)
                sampled = split == "train" and (number - 1) % stride == 0
                if sampled:
                    summaries["train sampled"]["XML frames"] += 1
                    summaries["train sampled"]["boxes"] += len(targets)
                    summaries["train sampled"]["empty frames"] += not targets
                    distributions["train sampled", "vehicles/frame"][len(targets)] += 1
                frame_ids = set()
                small_count = occluded_count = truncated_count = 0
                for target in targets:
                    track_id = target.get("id")
                    errors["duplicate ID within frame"] += track_id in frame_ids
                    errors["missing ID"] += track_id is None
                    frame_ids.add(track_id)
                    if track_id is not None:
                        track_ids.add(track_id)
                    attr = target.find("attribute")
                    label = attr.get("vehicle_type", "unknown")
                    truncation = float(attr.get("truncation_ratio", "nan"))
                    errors["invalid truncation ratio"] += not 0 <= truncation <= 1
                    errors["unknown class"] += label not in CLASSES
                    box = coordinates(target.find("box"))
                    valid = check_box(box, size, errors, "target")
                    area = box[2] * box[3]
                    scale = "invalid"
                    if valid:
                        scale = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                    overlaps = target.findall("occlusion/region_overlap")
                    occluders = []
                    for overlap in overlaps:
                        status = overlap.get("occlusion_status")
                        distributions[split, "occlusion status (regions)"][status] += 1
                        check_box(coordinates(overlap), size, errors, "overlap")
                        if status in OCCLUDED_BY:
                            occluders.append((OCCLUDED_BY[status], coordinates(overlap)))
                    ratio = occlusion_ratio(box, [r for _, r in occluders]) if valid and occluders else 0.0
                    sources = {source for source, _ in occluders}
                    root_scale = area ** .5 if valid else 0
                    ignored_part = ignore_fraction(box, integral) if valid and ignored else 0.0
                    truncated = 0 < truncation <= 1
                    small_count += scale == "small"
                    occluded_count += ratio > 0
                    truncated_count += truncated
                    categories = {
                        "class": label,
                        "size": scale,
                        "size (DETRAC)": (
                            "invalid" if not valid else
                            "small" if root_scale < 50 else "medium" if root_scale <= 150 else "large"
                        ),
                        "occlusion": (
                            "none" if ratio == 0 else "partial (0,.5]" if ratio <= .5 else "heavy (.5,1]"
                        ),
                        "occluded by": "none" if not sources else sources.pop() if len(sources) == 1 else "both",
                        "overlap annotated (any status)": "yes" if overlaps else "no",
                        "ignore overlap": (
                            "0" if ignored_part <= 0 else "(0,.5)" if ignored_part < .5 else "[.5,1]"
                        ),
                        "overlap regions/box": len(overlaps),
                        "truncation": (
                            "invalid" if not 0 <= truncation <= 1 else
                            "0" if truncation == 0 else
                            "(0,.1]" if truncation <= .1 else
                            "(.1,.5]" if truncation <= .5 else "(.5,1]"
                        ),
                    }
                    for metric, value in categories.items():
                        distributions[split, metric][value] += 1
                        if sampled:
                            distributions["train sampled", metric][value] += 1
                if split == "train" and filename in image_sizes:
                    scores = {
                        "small vehicles": small_count,
                        "occlusion": occluded_count,
                        "truncation": truncated_count,
                        "dense": len(targets),
                        "sparse": 1 if 0 < len(targets) <= 2 else 0,
                    }
                    weather_key = f"weather: {weather}"
                    scores[weather_key] = len(targets)
                    for reason, score in scores.items():
                        key = (reason, video)
                        if score > samples.get(key, (0,))[0]:
                            samples[key] = (score, path, directory / filename, number)
            summary["tracks"] += len(track_ids)
            extras = image_sizes.keys() - seen_frames.keys()
            errors["JPEG without XML frame"] += len(extras)
            if seen_frames:
                first, last = min(seen_frames.values()), max(seen_frames.values())
                for filename in extras:
                    frame_text = Path(filename).stem.removeprefix("img")
                    if not frame_text.isdigit():
                        errors["JPEG with unexpected filename"] += 1
                        continue
                    number = int(frame_text)
                    position = "before" if number < first else "after" if number > last else "inside"
                    distributions[split, "unmatched JPEG position"][position] += 1
    global_checks = {
        "videos in both splits": len(video_ids["train"] & video_ids["test"]),
        "image directories without XML": len(
            {path.name for path in image_root.iterdir() if path.is_dir()}
            - (video_ids["train"] | video_ids["test"])
        ),
    }
    selected = {}
    used_videos = set()
    for reason in sorted({reason for reason, _ in samples}):
        for _, path, image, number in sorted(
            (sample for (key, _), sample in samples.items() if key == reason),
            reverse=True,
        ):
            if path in used_videos:
                continue
            selected[reason] = (path, image, number)
            used_videos.add(path)
            break
    return summaries, distributions, issues, global_checks, selected


def _decode(path):
    try:
        with Image.open(path) as image:
            image.load()
        return None
    except Exception as error:  # noqa: BLE001 - report any decode failure
        return f"{path}: {error}"


def decode_all(root, workers=16):
    """Fully decode every JPEG (slower than the header check in `audit`)."""
    from multiprocessing import Pool

    paths = sorted((Path(root) / "DETRAC-Images").rglob("*.jpg"))
    with Pool(workers) as pool:
        failures = [r for r in pool.imap_unordered(_decode, paths, chunksize=256) if r]
    return len(paths), failures


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fully decode all UA-DETRAC JPEGs.")
    parser.add_argument("--root", default="data/raw/UA-DETRAC")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    total, failures = decode_all(args.root, args.workers)
    print(f"{total} JPEG decoded, {len(failures)} failed")
    print("\n".join(failures[:20]))
