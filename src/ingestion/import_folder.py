"""Import adapter: add a folder of labelled images to the raw data, as a new BATCH.

This is how data from any source other than the Roboflow project (your own photos, a Kaggle
dataset, another labelling tool) enters the pipeline. The adapter converts it to exactly what the
rest of the pipeline expects, so nothing downstream changes:

  data/raw/images/<batch>__<name>      the original file bytes, never modified
  data/raw/annotations/<image_id>.json an annotation in the same shape as Roboflow's (polygons or boxes)
  data/raw/manifest_extra.csv          one row per image, with source and batch_id
  configs/batches.csv                  one row per batch (who, when, how many, licence, note)

Labels are read from YOLO text files with the same name as the image (<name>.txt):
    class_id cx cy w h                    a box, all values between 0 and 1
    class_id x1 y1 x2 y2 x3 y3 ...        a polygon (at least 3 points), values between 0 and 1
Class ids are the ones in configs/data_config.yaml (class_names). The values are relative to the
image AS YOU SEE IT (upright). Images without a label file are NOT imported (they are listed).

The image id is the batch id plus the first 12 hex digits of the file checksum, so importing the
same folder twice adds nothing, and the same photo can never enter a batch twice.

After importing, record the new data in DVC and run the pipeline:
    dvc commit -f ingest
    dvc repro

    python -m src.ingestion.import_folder --images D:\\photos --labels D:\\photos_labels ^
        --batch-id own_photos_2026_12 --source own_photos --licence "own work" --note "night shots"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from src.ingestion.roboflow_ingest import MANIFEST_COLUMNS, extension_mismatch, inspect_image, safe_filename
from src.validation.common import load_config, resolve, utc_now, write_text_atomic
from src.validation.raw_integrity import EXTRA_MANIFEST

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXTRA_COLUMNS = MANIFEST_COLUMNS + ["source", "batch_id"]
BATCH_COLUMNS = ["batch_id", "source", "added_utc", "images", "objects", "licence", "note"]
BATCH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def parse_label_text(text: str, class_names: dict[int, str], width: float, height: float):
    """YOLO text -> (list of raw Roboflow-style objects, list of problems)."""
    objects, problems = [], []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        try:
            class_id, values = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"line {number}: not numbers")
            continue
        if class_id not in class_names:
            problems.append(f"line {number}: class id {class_id} is not in class_names")
            continue
        if any(not (-1e-3 <= v <= 1 + 1e-3) for v in values):
            problems.append(f"line {number}: values must be between 0 and 1 (relative coordinates)")
            continue
        values = [min(max(v, 0.0), 1.0) for v in values]
        label = class_names[class_id]
        if len(values) == 4:
            cx, cy, w, h = values[0] * width, values[1] * height, values[2] * width, values[3] * height
            if w <= 0 or h <= 0:
                problems.append(f"line {number}: box has no size")
                continue
            objects.append({"label": label, "x": cx, "y": cy, "width": w, "height": h})
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = [[values[i] * width, values[i + 1] * height] for i in range(0, len(values), 2)]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            objects.append({"label": label, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                            "width": x1 - x0, "height": y1 - y0, "points": points})
        else:
            problems.append(f"line {number}: expected 4 numbers (box) or at least 6 (polygon), got {len(values)}")
    return objects, problems


def upright_size(info: dict) -> tuple[int, int]:
    """Size of the image as it is viewed (EXIF orientations 5 to 8 swap width and height)."""
    width, height = info["width"], info["height"]
    if info["exif_orientation"] in (5, 6, 7, 8):
        return height, width
    return width, height


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def build_row(path: Path, labels_dir: Path | None, batch_id: str, source: str, class_names: dict[int, str]):
    """Inspect one image and its label file. Returns (manifest row, annotation dict, problems) or problems only."""
    info = inspect_image(path)
    if not info["readable"]:
        return None, None, [f"{path.name}: image cannot be read ({info['error']})"]
    label_path = (labels_dir / (path.stem + ".txt")) if labels_dir else None
    if label_path is None or not label_path.is_file():
        return None, None, [f"{path.name}: no label file"]
    width, height = upright_size(info)
    objects, problems = parse_label_text(label_path.read_text(encoding="utf-8-sig"), class_names, width, height)
    if problems:
        return None, None, [f"{path.name}: {p}" for p in problems]
    if not objects:
        return None, None, [f"{path.name}: label file has no objects"]

    image_id = f"{batch_id}-{info['sha256'][:12]}"
    annotation = {"image": {"id": image_id, "name": path.name,
                            "annotation": {"width": width, "height": height, "boxes": objects}}}
    saved = f"{batch_id}__{safe_filename(path.name)}"
    labels = Counter(o["label"] for o in objects)
    row = {
        "image_id": image_id, "original_name": path.name, "saved_filename": saved,
        "annotation_file": f"{image_id}.json", "status": "ok", "error": "", "warnings": "",
        "roboflow_split": "", "created_ms": "", "tags": "[]", "bytes": info["bytes"], "sha256": info["sha256"],
        "detected_format": info["format"], "extension_mismatch": extension_mismatch(path.name, info["format"]),
        "mode": info["mode"], "exif_orientation": info["exif_orientation"],
        "file_width": info["width"], "file_height": info["height"], "api_width": width, "api_height": height,
        "dims_match": (info["width"], info["height"]) == (width, height),
        "dims_match_if_swapped": (info["height"], info["width"]) == (width, height),
        "search_object_count": "", "json_object_count": len(objects), "count_match": "",
        "object_types": json.dumps({("polygon" if "points" in o else "rectangle"): 1 for o in objects}),
        "label_counts": json.dumps(dict(sorted(labels.items()))), "downloaded_now": True,
        "source": source, "batch_id": batch_id,
    }
    return row, annotation, []


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    paths = cfg["paths"]
    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    if not BATCH_ID.match(args.batch_id) or args.batch_id.lower() == "roboflow":
        print("ERROR: batch id may use letters, digits, '_' and '-' only (max 64) and cannot be 'roboflow'.")
        return 1
    images_dir = Path(args.images)
    labels_dir = Path(args.labels) if args.labels else None
    if not images_dir.is_dir() or (labels_dir and not labels_dir.is_dir()):
        print("ERROR: the images folder or the labels folder does not exist.")
        return 1

    raw_dir = resolve(paths["raw_dir"])
    out_images, out_ann = raw_dir / paths["images_subdir"], raw_dir / paths["annotations_subdir"]
    existing = {r["image_id"]: r for r in read_rows(raw_dir / EXTRA_MANIFEST)}
    existing_files = {r["saved_filename"].lower() for r in read_rows(raw_dir / "manifest.csv")} | \
                     {r["saved_filename"].lower() for r in existing.values()}

    files = sorted((p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()),
                   key=lambda p: p.name.lower())
    new_rows, annotations, sources, skipped_existing, problems = [], {}, {}, 0, []
    for path in files:
        row, annotation, issues = build_row(path, labels_dir, args.batch_id, args.source, class_names)
        if issues:
            problems += issues
            continue
        if row["image_id"] in existing or row["image_id"] in annotations:
            skipped_existing += 1
            continue
        if row["saved_filename"].lower() in existing_files:
            problems.append(f"{path.name}: file name {row['saved_filename']} already exists in the raw data")
            continue
        existing_files.add(row["saved_filename"].lower())
        new_rows.append(row)
        annotations[row["image_id"]] = annotation
        sources[row["image_id"]] = path

    n_objects = sum(int(r["json_object_count"]) for r in new_rows)
    print(f"Folder: {images_dir}  |  images found: {len(files)}")
    print(f"New images: {len(new_rows)} ({n_objects} objects)  |  already imported: {skipped_existing}  |  "
          f"not imported: {len(problems)}")
    for problem in problems[:25]:
        print("  NOT IMPORTED:", problem)
    if args.dry_run:
        print("Dry run: nothing was written.")
        return 1 if problems else 0
    if not new_rows:
        return 1 if problems else 0

    for image_id, row in ((r["image_id"], r) for r in new_rows):
        out_images.mkdir(parents=True, exist_ok=True)
        out_ann.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sources[image_id], out_images / row["saved_filename"])
        if hashlib.sha256((out_images / row["saved_filename"]).read_bytes()).hexdigest() != row["sha256"]:
            print(f"ERROR: copy of {row['original_name']} differs from the original. Stopping.")
            return 1
        write_text_atomic(out_ann / row["annotation_file"], json.dumps(annotations[image_id], indent=1))

    merged = sorted(list(existing.values()) + new_rows, key=lambda r: (r["batch_id"], r["image_id"]))
    write_rows(raw_dir / EXTRA_MANIFEST, merged, EXTRA_COLUMNS)

    registry_path = resolve("configs/batches.csv")
    registry = [r for r in read_rows(registry_path) if r["batch_id"] != args.batch_id]
    total_images = sum(1 for r in merged if r["batch_id"] == args.batch_id)
    total_objects = sum(int(r["json_object_count"]) for r in merged if r["batch_id"] == args.batch_id)
    registry.append({"batch_id": args.batch_id, "source": args.source, "added_utc": utc_now(),
                     "images": total_images, "objects": total_objects, "licence": args.licence, "note": args.note})
    write_rows(registry_path, sorted(registry, key=lambda r: r["batch_id"]), BATCH_COLUMNS)

    print(f"Imported into {raw_dir}. Batch '{args.batch_id}' now has {total_images} images.")
    print("Next: dvc commit -f ingest   then   dvc repro   (new images are assigned to splits; old ones never move)")
    return 1 if problems else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Import a folder of labelled images as a new batch")
    p.add_argument("--images", required=True, help="folder with the images")
    p.add_argument("--labels", help="folder with YOLO .txt label files (same names as the images)")
    p.add_argument("--batch-id", required=True, help="short name of this batch, e.g. own_photos_2026_12")
    p.add_argument("--source", required=True, help="where the data comes from, e.g. own_photos, kaggle_xyz")
    p.add_argument("--licence", default="", help="licence or permission for this data")
    p.add_argument("--note", default="")
    p.add_argument("--dry-run", action="store_true", help="check everything, write nothing")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
