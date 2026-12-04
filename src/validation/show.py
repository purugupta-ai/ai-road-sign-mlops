"""Make LARGE overlay pictures for chosen images, for manual review.

    python -m src.validation.show --names "80_png.jpg" "106_png.jpg"

Several images can share one original file name (copies), so every match is drawn.
Output goes to artifacts/overlays/review/ (derived files, ignored by Git).
Nothing in data/raw is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from src.validation.common import load_config, resolve
from src.validation.overlays import make_tile
from src.validation.raw_integrity import load_manifest


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    paths = cfg["paths"]
    raw_dir = resolve(paths["raw_dir"])
    out_dir = resolve(cfg["overlays"]["out_dir"]) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(raw_dir)
    size = (args.width, args.height)

    written = 0
    for name in args.names:
        matches = [r for r in rows if r["original_name"] == name]
        if not matches:
            print(f"NOT FOUND: {name}")
            continue
        for row in matches:
            path = raw_dir / paths["annotations_subdir"] / row["annotation_file"]
            image = json.loads(path.read_text(encoding="utf-8"))["image"]
            boxes = (image.get("annotation") or {}).get("boxes") or []
            labels = ", ".join(sorted({str(b.get("label", "?")) for b in boxes})) or "no objects"
            title = f"{name} | id {row['image_id']} | {labels}"
            tile = make_tile(raw_dir / paths["images_subdir"] / row["saved_filename"], boxes, title, size)
            target = out_dir / f"{row['image_id']}.jpg"
            tile.save(target, "JPEG", quality=90)
            print(f"wrote {target.name}   {title}")
            written += 1

    if written and args.open and os.name == "nt":
        os.startfile(out_dir)
    return 0 if written else 1


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Large overlay pictures for chosen images")
    p.add_argument("--names", nargs="+", required=True, help="original file names")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--height", type=int, default=700)
    p.add_argument("--no-open", dest="open", action="store_false", help="do not open the folder")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))