"""Flatten UA-DETRAC XML into box/frame/video tables for detailed EDA.

Each XML is parsed independently (one worker per video). Results are cached as
parquet so the notebook can reload them without re-parsing.

Usage:
    .venv/bin/python -m scripts.ua_detrac_tables [--root data/raw/UA-DETRAC] [--workers 16]
"""

from multiprocessing import Pool
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from scripts.audit_ua_detrac import (
    EXPECTED_SIZE,
    OCCLUDED_BY,
    coordinates,
    ignore_fraction,
    ignore_integral,
    occlusion_ratio,
)

CACHE_NAME = "eda_cache"


def _pairwise_max_iou(boxes):
    """For each box (x, y, w, h) return the max IoU with any other box in the same frame."""
    if len(boxes) < 2:
        return np.zeros(len(boxes))
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    iw = np.clip(np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0), 0, None)
    ih = np.clip(np.minimum(y1[:, None], y1) - np.maximum(y0[:, None], y0), 0, None)
    inter = iw * ih
    area = boxes[:, 2] * boxes[:, 3]
    iou = inter / np.maximum(area[:, None] + area - inter, 1e-9)
    np.fill_diagonal(iou, 0)
    return iou.max(1)


def parse_video(args):
    split, path, image_root = args
    sequence = ElementTree.parse(path).getroot()
    video = path.stem
    meta = sequence.find("sequence_attribute")
    ignored = [coordinates(b) for b in sequence.findall("ignored_region/box")]
    integral = ignore_integral(ignored, EXPECTED_SIZE)
    width, height = EXPECTED_SIZE
    ignore_area = integral[-1, -1] / (width * height)
    jpegs = sorted(p.name for p in (image_root / video).glob("*.jpg"))

    rows, frames = [], []
    for frame in sequence.findall("frame"):
        number = int(frame.get("num"))
        targets = frame.findall("target_list/target")
        frames.append((split, video, number, len(targets)))
        boxes = np.array([coordinates(t.find("box")) for t in targets]) if targets else np.zeros((0, 4))
        max_iou = _pairwise_max_iou(boxes)
        for target, box, crowd in zip(targets, boxes, max_iou):
            attr = target.find("attribute")
            regions = {"vehicle": [], "background": []}
            n_front = 0
            for overlap in target.findall("occlusion/region_overlap"):
                status = overlap.get("occlusion_status")
                if status in OCCLUDED_BY:
                    regions[OCCLUDED_BY[status]].append(coordinates(overlap))
                else:
                    n_front += 1
            box = tuple(box)
            valid = box[2] > 0 and box[3] > 0
            all_regions = regions["vehicle"] + regions["background"]
            rows.append((
                split, video, number, int(target.get("id")), attr.get("vehicle_type"),
                *box,
                float(attr.get("truncation_ratio")),
                float(attr.get("orientation")), float(attr.get("speed")),
                int(float(attr.get("trajectory_length"))),
                occlusion_ratio(box, all_regions) if valid and all_regions else 0.0,
                occlusion_ratio(box, regions["vehicle"]) if valid and regions["vehicle"] else 0.0,
                occlusion_ratio(box, regions["background"]) if valid and regions["background"] else 0.0,
                n_front,
                ignore_fraction(box, integral) if valid and ignored else 0.0,
                float(crowd),
            ))
    video_row = (
        split, video, meta.get("sence_weather"), meta.get("camera_state"),
        len(ignored), float(ignore_area), len(jpegs), len(frames),
    )
    return rows, frames, video_row


BOX_COLUMNS = [
    "split", "video", "frame", "track", "cls", "left", "top", "w", "h",
    "truncation", "orientation", "speed", "trajectory_length",
    "occ", "occ_vehicle", "occ_background", "n_occluding_other",
    "ignore_frac", "max_iou",
]
FRAME_COLUMNS = ["split", "video", "frame", "n_boxes"]
VIDEO_COLUMNS = [
    "split", "video", "weather", "camera", "n_ignore_regions",
    "ignore_area_frac", "n_jpeg", "n_xml_frames",
]


def build_tables(root, workers=16):
    root = Path(root)
    jobs = [
        (split, path, root / "DETRAC-Images")
        for split in ("train", "test")
        for path in sorted((root / f"DETRAC-{split.title()}-Annotations-XML").glob("*.xml"))
    ]
    with Pool(workers) as pool:
        results = pool.map(parse_video, jobs)
    boxes = pd.DataFrame([r for res in results for r in res[0]], columns=BOX_COLUMNS)
    frames = pd.DataFrame([f for res in results for f in res[1]], columns=FRAME_COLUMNS)
    videos = pd.DataFrame([res[2] for res in results], columns=VIDEO_COLUMNS)
    for df in (boxes, frames, videos):
        df["split"] = df["split"].astype("category")
    boxes["cls"] = boxes["cls"].astype("category")
    boxes["area"] = boxes.w * boxes.h
    boxes["sqrt_area"] = np.sqrt(boxes.area)
    boxes["aspect"] = boxes.w / boxes.h
    boxes["cx"] = boxes.left + boxes.w / 2
    boxes["cy"] = boxes.top + boxes.h / 2
    return boxes, frames, videos


def _luma(path):
    from PIL import Image

    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").reduce(4), dtype=np.float32)
    return float(gray.mean()), float(gray.std())


def video_brightness(root, frames_per_video=12, workers=16):
    """Mean/std grey level (0-255) on evenly spaced JPEGs of each video."""
    image_root = Path(root) / "DETRAC-Images"
    jobs = []
    for directory in sorted(p for p in image_root.iterdir() if p.is_dir()):
        images = sorted(directory.glob("*.jpg"))
        picks = np.linspace(0, len(images) - 1, min(frames_per_video, len(images))).astype(int)
        jobs += [(directory.name, images[i]) for i in picks]
    with Pool(workers) as pool:
        values = pool.map(_luma, [path for _, path in jobs])
    df = pd.DataFrame([(video, *value) for (video, _), value in zip(jobs, values)],
                      columns=["video", "luma_mean", "luma_std"])
    return df.groupby("video", as_index=False).mean()


def load_tables(root, cache_dir=None, workers=16, rebuild=False):
    """Load cached tables or build them. Cache defaults to <root>/../eda_cache (outside Git)."""
    cache = Path(cache_dir) if cache_dir else Path(root).parent / CACHE_NAME
    names = ("boxes", "frames", "videos")
    paths = [cache / f"{name}.parquet" for name in names]
    if not rebuild and all(p.is_file() for p in paths):
        return tuple(pd.read_parquet(p) for p in paths)
    tables = build_tables(root, workers)
    cache.mkdir(parents=True, exist_ok=True)
    for table, path in zip(tables, paths):
        table.to_parquet(path, index=False)
    return tables


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/raw/UA-DETRAC")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    start = time.time()
    boxes, frames, videos = load_tables(args.root, workers=args.workers, rebuild=True)
    print(f"{len(boxes):,} boxes, {len(frames):,} frames, {len(videos)} videos "
          f"in {time.time() - start:.0f}s")
