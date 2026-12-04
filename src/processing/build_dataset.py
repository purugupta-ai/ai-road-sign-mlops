"""Build the training datasets from the validated, split data.

For every image that has a split (train / val / test):
  1. open it upright (EXIF rotation applied), so it matches the annotation frame
  2. cut away solid black bars (letterbox / pillarbox) when the image was flagged, and shift
     the polygons and boxes with it. Without this a model could learn "black bars" instead of
     reflectivity (the bars are far more common in one class)
  3. write the detector files: image + one box per object (YOLO text format, normalised), and the
     polygons next to them (the detector trains on the boxes; polygons are kept for later use)
  4. write one crop per object for the crop classifier (a margin of context around the box)

Nothing is augmented here. Augmentation is applied while training, to the training split only.

Reads : data/raw (images, annotations, manifest.csv), data/validated (labels_curated.csv,
        letterbox.csv), data/splits/split_assignments.csv
Writes: data/processed/yolo/{images,labels,polygons}/<split>/, data/processed/yolo/data.yaml,
        data/processed/crops/<split>/<class>/, processed_images.csv, crops.csv, processing_log.csv,
        artifacts/reports/processing_report.md and .json

The output folder is deleted and rebuilt on every run (it holds derived files only).

    python -m src.processing.build_dataset
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from src.validation.common import PROJECT_ROOT, git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.geometry import to_float_points
from src.validation.letterbox import load_gray_thumb, measure_bars
from src.validation.overlays import load_upright_rgb
from src.validation.raw_integrity import load_manifest
from src.validation.report import write_csv

SPLITS = ("train", "val", "test")
IMAGE_COLUMNS = ["image_id", "image_name", "split", "file", "width", "height", "orig_width", "orig_height",
                 "bars_cropped", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "scale", "n_objects", "n_dropped"]
CROP_COLUMNS = ["file", "image_id", "obj_index", "split", "label", "class_id",
                "x0", "y0", "x1", "y1", "width", "height"]
LOG_COLUMNS = ["action", "image_id", "obj_index", "detail"]


# --------------------------------------------------------------------------
# Geometry helpers (pure functions)
# --------------------------------------------------------------------------
def content_box_result(image: Image.Image, black_max_value: int, min_content_fraction: float):
    """(box, reason): the picture without solid black bars, or (None, why nothing is cut).

    The content box is the bounding box of all pixels brighter than black_max_value, which is the
    same as removing every outer row and column whose brightest pixel is <= black_max_value.
    """
    gray = image.convert("L")
    bright = gray.point(lambda v: 255 if v > black_max_value else 0)
    box = bright.getbbox()
    if box is None:
        return None, "the image is entirely dark, so no bars can be told from content"
    x0, y0, x1, y1 = box
    share = (x1 - x0) * (y1 - y0) / (image.width * image.height)
    if share < min_content_fraction:
        return None, f"only {share:.0%} of the image would remain, which is less than the safety limit"
    if (x0, y0, x1, y1) == (0, 0, image.width, image.height):
        return None, "no black bars at the edges at this threshold"
    return box, ""


def content_box(image: Image.Image, black_max_value: int, min_content_fraction: float):
    """Just the box of content_box_result (None when nothing should be cut)."""
    return content_box_result(image, black_max_value, min_content_fraction)[0]


def shift_box(box, dx, dy, width, height):
    """Move a box by (-dx, -dy) and clip it to the new image. Returns (box, share_of_area_kept)."""
    x0, y0, x1, y1 = box[0] - dx, box[1] - dy, box[2] - dx, box[3] - dy
    area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
    cx0, cy0, cx1, cy1 = max(x0, 0.0), max(y0, 0.0), min(x1, float(width)), min(y1, float(height))
    kept = max(cx1 - cx0, 0.0) * max(cy1 - cy0, 0.0)
    return (cx0, cy0, cx1, cy1), (kept / area if area > 0 else 0.0)


def shift_polygon(points, dx, dy, width, height):
    return [(min(max(x - dx, 0.0), float(width)), min(max(y - dy, 0.0), float(height))) for x, y in points]


def expand_box(box, margin, width, height):
    """Grow a box by `margin` of its own width and height on every side, clipped to the image."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    return (max(box[0] - margin * bw, 0.0), max(box[1] - margin * bh, 0.0),
            min(box[2] + margin * bw, float(width)), min(box[3] + margin * bh, float(height)))


def yolo_box_line(class_id: int, box, width, height) -> str:
    cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    w, h = (box[2] - box[0]) / width, (box[3] - box[1]) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def yolo_polygon_line(class_id: int, points, width, height) -> str:
    return f"{class_id} " + " ".join(f"{x / width:.6f} {y / height:.6f}" for x, y in points)


def box_corners(box):
    return [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]


# --------------------------------------------------------------------------
# One image
# --------------------------------------------------------------------------
def raw_polygons(annotation_path: Path) -> dict[int, list]:
    """obj_index -> polygon points (floats) from the raw annotation, for objects that have a polygon."""
    image = json.loads(annotation_path.read_text(encoding="utf-8"))["image"]
    result = {}
    for index, raw in enumerate((image.get("annotation") or {}).get("boxes") or []):
        if raw.get("points"):
            points = to_float_points(raw["points"])
            if points and len(points) >= 3:
                result[index] = points
    return result


def process_image(row: dict, objects: list[dict], polygons: dict[int, list], src_path: Path, pcfg: dict,
                  black_max_value: int, flagged: bool, out_root: Path, log: list) -> dict | None:
    """Write the files of one image. Returns a result dict, or None when nothing could be written."""
    image_id, split = row["image_id"], row["split"]
    full = load_upright_rgb(src_path)
    ann_w, ann_h = float(objects[0]["img_w"]), float(objects[0]["img_h"])
    if abs(full.width - ann_w) > 1 or abs(full.height - ann_h) > 1:
        log.append({"action": "size_mismatch", "image_id": image_id, "obj_index": "",
                    "detail": f"upright image {full.width}x{full.height} vs annotation {ann_w:g}x{ann_h:g}"})
        return None

    dx = dy = 0
    cropped = False
    if flagged and pcfg["crop_bars"]:
        box, reason = content_box_result(full, int(pcfg.get("bar_threshold", black_max_value)),
                                         float(pcfg["min_content_fraction"]))
        if box is not None:
            full = full.crop(box)
            dx, dy = box[0], box[1]
            cropped = True
        else:
            log.append({"action": "bars_not_cropped", "image_id": image_id, "obj_index": "",
                        "detail": f"flagged as padded but not cut: {reason}"})
    width, height = full.size

    kept = []
    for o in objects:
        index = int(o["obj_index"])
        box0 = (float(o["x_min"]), float(o["y_min"]), float(o["x_max"]), float(o["y_max"]))
        box, retention = shift_box(box0, dx, dy, width, height)
        if retention < float(pcfg["min_object_retention"]) or min(box[2] - box[0], box[3] - box[1]) < float(pcfg["min_box_side_px"]):
            log.append({"action": "object_dropped_by_crop", "image_id": image_id, "obj_index": index,
                        "detail": f"{o['label']}: {retention:.2f} of the box remains after cutting the bars"})
            continue
        if retention < 0.98:
            log.append({"action": "object_trimmed_by_crop", "image_id": image_id, "obj_index": index,
                        "detail": f"{o['label']}: {retention:.2f} of the box remains"})
        points = polygons.get(index)
        poly = shift_polygon(points, dx, dy, width, height) if points else box_corners(box)
        kept.append((o, index, box, poly))
    if not kept:
        log.append({"action": "image_without_objects", "image_id": image_id, "obj_index": "",
                    "detail": "every object was dropped"})
        return None

    scale = 1.0
    out_img = full
    if pcfg["max_side"] and max(width, height) > int(pcfg["max_side"]):
        scale = int(pcfg["max_side"]) / max(width, height)
        out_img = full.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)

    yolo = out_root / "yolo"
    for sub in ("images", "labels", "polygons"):
        (yolo / sub / split).mkdir(parents=True, exist_ok=True)
    out_img.save(yolo / "images" / split / f"{image_id}.jpg", quality=int(pcfg["jpeg_quality"]))
    (yolo / "labels" / split / f"{image_id}.txt").write_text(
        "\n".join(yolo_box_line(int(o["class_id"]), box, width, height) for o, _, box, _ in kept) + "\n",
        encoding="utf-8", newline="\n")
    (yolo / "polygons" / split / f"{image_id}.txt").write_text(
        "\n".join(yolo_polygon_line(int(o["class_id"]), poly, width, height) for o, _, _, poly in kept) + "\n",
        encoding="utf-8", newline="\n")

    crops = []
    for o, index, box, _ in kept:
        cb = expand_box(box, float(pcfg["crop_margin"]), width, height)
        x0, y0, x1, y1 = (int(cb[0]), int(cb[1]), int(round(cb[2])), int(round(cb[3])))
        if min(x1 - x0, y1 - y0) < int(pcfg["min_crop_side_px"]):
            log.append({"action": "crop_too_small", "image_id": image_id, "obj_index": index,
                        "detail": f"{o['label']}: crop {x1 - x0}x{y1 - y0}px is below the minimum"})
            continue
        folder = out_root / "crops" / split / o["label"]
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{image_id}_{index:02d}.jpg"
        full.crop((x0, y0, x1, y1)).save(folder / name, quality=int(pcfg["jpeg_quality"]))
        crops.append({"file": f"{split}/{o['label']}/{name}", "image_id": image_id, "obj_index": index,
                      "split": split, "label": o["label"], "class_id": o["class_id"],
                      "x0": x0, "y0": y0, "x1": x1, "y1": y1, "width": x1 - x0, "height": y1 - y0})

    return {"image": {"image_id": image_id, "image_name": row["image_name"], "split": split,
                      "file": f"{split}/{image_id}.jpg", "width": out_img.width, "height": out_img.height,
                      "orig_width": int(ann_w), "orig_height": int(ann_h), "bars_cropped": cropped,
                      "crop_x0": dx, "crop_y0": dy, "crop_x1": dx + width, "crop_y1": dy + height,
                      "scale": round(scale, 6), "n_objects": len(kept), "n_dropped": len(objects) - len(kept)},
            "crops": crops, "labels": Counter(o["label"] for o, _, _, _ in kept)}


# --------------------------------------------------------------------------
# Verification (reads the written files back; independent of the in-memory results)
# --------------------------------------------------------------------------
def verify_output(out_root: Path, class_names: dict[int, str], processed: list[dict], crops: list[dict]) -> tuple[list[str], dict]:
    """Return (problems, counts read from disk: split -> label -> objects)."""
    problems: list[str] = []
    counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    yolo = out_root / "yolo"
    seen: dict[str, str] = {}
    for split in SPLITS:
        images = {p.stem for p in (yolo / "images" / split).glob("*.jpg")} if (yolo / "images" / split).is_dir() else set()
        labels = {p.stem for p in (yolo / "labels" / split).glob("*.txt")} if (yolo / "labels" / split).is_dir() else set()
        if images != labels:
            problems.append(f"{split}: {len(images ^ labels)} image/label files have no partner")
        for stem in images:
            if stem in seen:
                problems.append(f"image {stem} is in both {seen[stem]} and {split}")
            seen[stem] = split
        for stem in sorted(labels):
            text = (yolo / "labels" / split / f"{stem}.txt").read_text(encoding="utf-8").strip().splitlines()
            if not text:
                problems.append(f"{split}/{stem}: empty label file")
            for line in text:
                parts = line.split()
                try:
                    class_id, values = int(parts[0]), [float(v) for v in parts[1:]]
                except (ValueError, IndexError):
                    problems.append(f"{split}/{stem}: unreadable label line {line!r}")
                    continue
                if class_id not in class_names or len(values) != 4:
                    problems.append(f"{split}/{stem}: bad class or field count in {line!r}")
                    continue
                cx, cy, w, h = values
                if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx - w / 2 + 1e-5 and cx + w / 2 <= 1 + 1e-5
                        and 0 <= cy - h / 2 + 1e-5 and cy + h / 2 <= 1 + 1e-5):
                    problems.append(f"{split}/{stem}: box outside the image in {line!r}")
                counts[split][class_names[class_id]] += 1
    on_disk = {(c["split"], c["label"], c["file"]) for c in crops if (out_root / "crops" / c["file"]).is_file()}
    if len(on_disk) != len(crops):
        problems.append(f"{len(crops) - len(on_disk)} crops listed in crops.csv are missing on disk")
    if sum(1 for _ in (out_root / "crops").rglob("*.jpg")) != len(crops):
        problems.append("the crops folder holds files that crops.csv does not list")
    return problems, {s: dict(c) for s, c in counts.items()}


def compare_with_split(disk_counts: dict, split_metrics: dict, dropped: Counter, labels: list[str]) -> list[str]:
    """Objects per split and class on disk must equal the split's objects minus the logged drops."""
    problems = []
    for split in SPLITS:
        for label in labels:
            expected = split_metrics["objects"][split][label] - dropped.get((split, label), 0)
            found = disk_counts[split].get(label, 0)
            if found != expected:
                problems.append(f"{split}/{label}: {found} objects on disk, expected {expected} "
                                f"(split has {split_metrics['objects'][split][label]}, dropped {dropped.get((split, label), 0)})")
    return problems


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def report_markdown(summary: dict) -> str:
    labels = summary["labels"]
    out = ["# Processed dataset", "",
           f"- Generated (UTC): {summary['generated_utc']}",
           f"- Code commit: `{summary.get('git_commit')}` (code changed since commit: {summary.get('git_dirty')})",
           f"- Parameters: {summary['parameters']}",
           f"- **Verdict: {summary['verdict']}**", "",
           "Upright images, black bars cut away where flagged, boxes for the detector (polygons kept in "
           "`polygons/`), one crop per object for the classifier. No augmentation is applied here.", "",
           "## Images and objects per split", ""]
    rows = []
    for s in SPLITS:
        rows.append([s, summary["images"][s]] + [summary["objects"][s].get(l, 0) for l in labels]
                    + [summary["crops"][s].get(l, 0) for l in labels])
    out.append(md_table(["split", "images"] + [f"{l} objects" for l in labels] + [f"{l} crops" for l in labels], rows))
    out += ["", "## What was changed", "",
            f"- Images with black bars cut away: {summary['bars_cropped']} (of {summary['flagged_images']} flagged)",
            f"- Images scaled down to at most {summary['parameters']['max_side']}px on the long side: {summary['downscaled']}",
            f"- Objects dropped by the bar cut: {summary['dropped_by_crop']}",
            f"- Objects trimmed by the bar cut: {summary['trimmed_by_crop']}",
            f"- Crops skipped because they are too small: {summary['crops_too_small']}", "",
            "## Padding left after processing (measured on the processed images)", ""]
    res = summary["residual_padding"]
    out.append(md_table(["", "images", "still padded"],
                        [["all", res["images"], res["flagged"]]]))
    out += ["", f"Of the {summary['flagged_images']} images flagged as padded, {summary['bars_cropped']} were cut."]
    out += [f"- Still padded: {e['image_name']} ({e['image_id']}): {e['pad_fraction']}, {e['kind']}" for e in res.get("list", [])]
    out += [f"- Not cut: {e}" for e in summary.get("not_cut", [])]
    out += ["", "## Problems", ""]
    out += [f"- {p}" for p in summary["problems"]] or ["None."]
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    pcfg, paths, lcfg = cfg["processing"], cfg["paths"], cfg["letterbox"]
    raw_dir, validated = resolve(paths["raw_dir"]), resolve(paths["validated_dir"])
    out_root, reports_dir = resolve(pcfg["out_dir"]), resolve(paths["reports_dir"])
    split_dir = resolve(cfg["split"]["out_dir"])
    for needed in (validated / "labels_curated.csv", validated / "letterbox.csv",
                   split_dir / "split_assignments.csv", split_dir / "split_summary.json", raw_dir / "manifest.csv"):
        if not needed.is_file():
            print(f"ERROR: {needed} not found. Run the split stage first.")
            return 1
    protected = {PROJECT_ROOT, raw_dir, validated, split_dir, reports_dir}
    if out_root in protected or any(out_root in p.parents for p in protected):
        print(f"ERROR: processing.out_dir {out_root} would delete source data. Choose a separate folder.")
        return 1

    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    labels = [class_names[k] for k in sorted(class_names)]
    manifest = {r["image_id"]: r for r in load_manifest(raw_dir)}
    flagged = {r["image_id"]: r["letterboxed"] == "True" for r in read_rows(validated / "letterbox.csv")}
    by_image: dict[str, list[dict]] = defaultdict(list)
    for o in read_rows(validated / "labels_curated.csv"):
        by_image[o["image_id"]].append(o)
    rows = [r for r in read_rows(split_dir / "split_assignments.csv") if r["split"] in SPLITS]
    split_metrics = json.loads((split_dir / "split_summary.json").read_text(encoding="utf-8"))["metrics"]

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    log: list[dict] = []
    processed: list[dict] = []
    crops: list[dict] = []
    problems: list[str] = []
    for row in tqdm(sorted(rows, key=lambda r: r["image_id"]), desc="Processing", unit="img"):
        image_id = row["image_id"]
        objects = sorted(by_image.get(image_id, []), key=lambda o: int(o["obj_index"]))
        if not objects:
            problems.append(f"{image_id}: has a split but no curated objects")
            continue
        entry = manifest[image_id]
        polygons = raw_polygons(raw_dir / paths["annotations_subdir"] / entry["annotation_file"])
        result = process_image(row, objects, polygons, raw_dir / paths["images_subdir"] / entry["saved_filename"],
                               pcfg, int(lcfg["black_max_value"]), flagged.get(image_id, False), out_root, log)
        if result is None:
            problems.append(f"{image_id}: could not be processed (see processing_log.csv)")
            continue
        processed.append(result["image"])
        crops.extend(result["crops"])

    write_csv(out_root / "processed_images.csv", processed, IMAGE_COLUMNS)
    write_csv(out_root / "crops.csv", crops, CROP_COLUMNS)
    write_csv(out_root / "processing_log.csv", log, LOG_COLUMNS)
    names_block = "\n".join(f"  {k}: {class_names[k]}" for k in sorted(class_names))
    write_text_atomic(out_root / "yolo" / "data.yaml",
                      "# 'path' is left out on purpose: Ultralytics then uses the folder of this file\n"
                      f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names_block}\n")

    dropped = Counter()
    for entry in log:
        if entry["action"] == "object_dropped_by_crop":
            split = next(r["split"] for r in rows if r["image_id"] == entry["image_id"])
            dropped[(split, next(o["label"] for o in by_image[entry["image_id"]]
                                 if int(o["obj_index"]) == int(entry["obj_index"])))] += 1
    disk_problems, disk_counts = verify_output(out_root, class_names, processed, crops)
    problems += disk_problems
    problems += compare_with_split(disk_counts, split_metrics, dropped, labels)

    residual = Counter()
    still_padded = []
    for item in tqdm(processed, desc="Re-measuring padding", unit="img"):
        gray = load_gray_thumb(out_root / "yolo" / "images" / item["file"].split("/")[0] / f"{item['image_id']}.jpg",
                               int(lcfg["thumb_max_side"]))
        residual["images"] += 1
        bars = measure_bars(gray, int(lcfg["black_max_value"]), float(lcfg["min_pad_fraction"]))
        residual["flagged"] += bool(bars["letterboxed"])
        if bars["letterboxed"]:
            still_padded.append({"image_id": item["image_id"], "image_name": item["image_name"],
                                 "pad_fraction": round(bars["pad_fraction"], 4), "kind": bars["kind"]})

    crops_by = {s: Counter(c["label"] for c in crops if c["split"] == s) for s in SPLITS}
    summary = {
        "generated_utc": utc_now(), **git_info(), "parameters": dict(pcfg), "labels": labels,
        "images": {s: sum(1 for p in processed if p["split"] == s) for s in SPLITS},
        "objects": disk_counts, "crops": {s: dict(c) for s, c in crops_by.items()},
        "flagged_images": sum(1 for p in processed if flagged.get(p["image_id"])),
        "bars_cropped": sum(1 for p in processed if p["bars_cropped"]),
        "downscaled": sum(1 for p in processed if p["scale"] < 1),
        "dropped_by_crop": sum(dropped.values()),
        "trimmed_by_crop": sum(1 for e in log if e["action"] == "object_trimmed_by_crop"),
        "crops_too_small": sum(1 for e in log if e["action"] == "crop_too_small"),
        "residual_padding": {"images": residual["images"], "flagged": residual["flagged"], "list": still_padded},
        "not_cut": [e["image_id"] + ": " + e["detail"] for e in log if e["action"] == "bars_not_cropped"],
        "problems": problems, "verdict": "FAIL" if problems else "PASS"}
    write_text_atomic(reports_dir / "processing_report.json", json.dumps(summary, indent=2))
    write_text_atomic(reports_dir / "processing_report.md", report_markdown(summary))

    print("=== Processing summary ===")
    for s in SPLITS:
        parts = ", ".join(f"{l}={disk_counts[s].get(l, 0)}" for l in labels)
        crop_parts = ", ".join(f"{l}={crops_by[s].get(l, 0)}" for l in labels)
        print(f"{s:6s} images={summary['images'][s]:4d}  objects: {parts}  crops: {crop_parts}")
    print(f"Bars cut away: {summary['bars_cropped']} of {summary['flagged_images']} flagged  |  "
          f"still padded afterwards: {residual['flagged']} of {residual['images']}")
    for entry in still_padded:
        print(f"  still padded: {entry['image_name']} ({entry['image_id']}) {entry['pad_fraction']} {entry['kind']}")
    for entry in summary["not_cut"]:
        print(f"  not cut: {entry}")
    print(f"Downscaled: {summary['downscaled']}  |  objects dropped by the bar cut: {summary['dropped_by_crop']}  |  "
          f"trimmed: {summary['trimmed_by_crop']}  |  crops too small: {summary['crops_too_small']}")
    print(f"VERDICT: {summary['verdict']}")
    for problem in problems[:20]:
        print("  PROBLEM:", problem)
    print(f"Report: {reports_dir / 'processing_report.md'}")
    return 1 if problems else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the YOLO dataset and the classifier crops")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
