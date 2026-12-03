"""Save sample images with vehicle boxes, labels and ignore regions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

from src.data.ua_detrac import UADetracDataset


def main(argv: Sequence[str] | None = None) -> int:
    """Read selected dataset frames and save annotated PNG images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Dataset folder containing the nested folders")
    parser.add_argument("--split", choices=("train", "test"), default="train", help="Official XML split")
    parser.add_argument("--video", help="One video ID, for example MVI_20011")
    parser.add_argument("--stride", type=int, default=10, help="Frame sampling interval, starting at 1")
    parser.add_argument("--count", type=int, default=6, help="Maximum number of evenly spaced samples")
    parser.add_argument("--output", default="outputs/ua_detrac_preview", help="Folder for PNG images")
    parser.add_argument("--mask-ignored", action="store_true", help="Show training ignore masking")
    args = parser.parse_args(argv)

    if args.count <= 0 or args.stride <= 0:
        parser.error("--count and --stride must be positive")
    if args.mask_ignored and args.split != "train":
        parser.error("--mask-ignored is only available for the train split")

    dataset = UADetracDataset(
        args.root,
        split=args.split,
        video_ids=[args.video] if args.video else None,
        stride=args.stride,
        mask_ignored=args.mask_ignored,
    )
    if len(dataset) == 0:
        parser.error("No sampled XML frames found")

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    colors = ((0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 128, 0))
    count = min(args.count, len(dataset))

    # Spread samples across the selected frames without loading every image.
    for sample_number in range(count):
        index = sample_number * len(dataset) // count
        image, target = dataset[index]
        pixels = image.permute(1, 2, 0).mul(255).round().byte().numpy()
        preview = Image.fromarray(pixels)
        draw = ImageDraw.Draw(preview)

        for box, label, track_id in zip(
            target["boxes"].tolist(),
            target["labels"].tolist(),
            target["track_ids"].tolist(),
        ):
            color = colors[label]
            draw.rectangle(box, outline=color, width=2)
            text = f"{dataset.class_names[label]} #{track_id}"
            draw.text((box[0], max(0, box[1] - 12)), text, fill=color)

        # Yellow borders show ignore regions, including regions filled with gray.
        for box in target["ignored_regions"].tolist():
            draw.rectangle(box, outline=(255, 255, 0), width=2)

        name = f"{target['video_id']}_img{target['frame_num']:05d}.png"
        path = output / name
        preview.save(path)
        print(f"{path}: {len(target['boxes'])} boxes")

    print(f"Saved {count} preview images to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
