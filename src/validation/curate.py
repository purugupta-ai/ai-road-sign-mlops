"""Curation stage: turn the validated objects into the label table used for training.

Inputs (never modified):
    data/validated/objects.csv, images.csv       written by run_validation
    configs/label_corrections.csv                decisions by the data owner
    configs/image_exclusions.csv                 images left out of training and evaluation
Outputs:
    data/validated/labels_curated.csv            one row per kept object
    data/validated/images_curated.csv            one row per image (included or excluded)
    data/validated/curation_log.csv              every decision, with its reason
    artifacts/reports/curation_report.json

Order of work:
  1. Label corrections (relabel / drop). A correction names the image AND the object's box, so it
     cannot hit the wrong object if object numbers shift after a re-ingestion. A correction that
     matches nothing is an ERROR (it is stale) and stops the stage: nothing is written.
  2. Image exclusions.
  3. Redundant objects: same class, same image, IoU >= threshold -> keep the first, drop the rest.

data/raw is never touched.

    python -m src.validation.curate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.geometry import iou
from src.validation.report import write_csv

CORRECTION_COLUMNS = ["image_id", "obj_index", "action", "expect_label", "expect_box",
                      "new_label", "reason", "decided_by", "decided_on"]
EXCLUSION_COLUMNS = ["image_id", "reason"]
OBJECT_COLUMNS = ["image_id", "image_name", "obj_index", "label", "class_id", "kind",
                  "img_w", "img_h", "x_min", "y_min", "x_max", "y_max"]
CURATED_COLUMNS = ["image_id", "image_name", "obj_index", "label", "class_id", "label_original",
                   "kind", "n_points", "img_w", "img_h", "x_min", "y_min", "x_max", "y_max",
                   "box_w", "box_h", "area_ratio", "fill_ratio"]
LOG_COLUMNS = ["action", "image_id", "image_name", "obj_index", "detail"]
IMAGE_COLUMNS = ["image_id", "image_name", "included", "exclusion_reason", "n_objects_kept"]


def read_rows(path: Path, required: list[str]) -> list[dict]:
    """Read a CSV file. A missing file gives no rows; missing columns are an error."""
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:     # utf-8-sig also accepts a BOM
        reader = csv.DictReader(fh)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing column(s) {missing}")
        return [row for row in reader if any((v or "").strip() for v in row.values())]


def parse_box(text: str) -> tuple[float, float, float, float]:
    parts = [float(p) for p in (text or "").replace(",", ";").split(";") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"expect_box needs 4 numbers (x_min;y_min;x_max;y_max), got {text!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def row_box(o: dict) -> tuple[float, float, float, float]:
    return (float(o["x_min"]), float(o["y_min"]), float(o["x_max"]), float(o["y_max"]))


def box_close(a, b, tol: float) -> bool:
    return all(abs(p - q) <= tol for p, q in zip(a, b))


def _log(log: list, action: str, o: dict, detail: str) -> None:
    log.append({"action": action, "image_id": o["image_id"], "image_name": o.get("image_name", ""),
                "obj_index": o["obj_index"], "detail": detail})


def apply_corrections(objs: list[dict], corrections: list[dict], class_ids: dict[str, int],
                      tol: float, log: list) -> list[str]:
    """Apply relabel / drop corrections in place. Returns a list of problems (empty = fine)."""
    problems: list[str] = []
    by_image: dict[str, list[dict]] = defaultdict(list)
    for o in objs:
        by_image[o["image_id"]].append(o)

    for number, c in enumerate(corrections, start=2):            # row 1 of the file is the header
        where = f"label_corrections.csv row {number}"
        image_id = (c.get("image_id") or "").strip()
        action = (c.get("action") or "").strip().lower()
        expect_label = (c.get("expect_label") or "").strip()
        new_label = (c.get("new_label") or "").strip()
        reason = (c.get("reason") or "").strip()

        if image_id not in by_image:
            problems.append(f"{where}: image id {image_id!r} is not in the validated objects")
            continue
        if action not in ("relabel", "drop"):
            problems.append(f"{where}: action must be 'relabel' or 'drop', got {action!r}")
            continue
        if expect_label not in class_ids:
            problems.append(f"{where}: expect_label {expect_label!r} is not a known class")
            continue
        if action == "relabel" and new_label not in class_ids:
            problems.append(f"{where}: new_label {new_label!r} is not a known class")
            continue
        try:
            box = parse_box(c.get("expect_box") or "")
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue

        near = [o for o in by_image[image_id] if o["status"] == "kept" and box_close(row_box(o), box, tol)]
        to_fix = [o for o in near if o["label"] == expect_label]

        if action == "relabel":
            already = [o for o in near if o["label"] == new_label]
            if len(to_fix) == 1:
                target = to_fix[0]
                target["label"] = new_label
                target["class_id"] = str(class_ids[new_label])
                _log(log, "relabel", target, f"{expect_label} -> {new_label}: {reason}")
            elif not to_fix and already:
                _log(log, "correction_already_in_source", already[0],
                     f"already {new_label} in the ingested data: {reason}")
            else:
                problems.append(
                    f"{where}: found {len(to_fix)} object(s) labelled {expect_label!r} near that box in "
                    f"image {image_id} (expected exactly 1). If you already fixed this in Roboflow and "
                    f"re-ingested, delete this row.")
        else:
            if len(to_fix) == 1:
                target = to_fix[0]
                target["status"] = "dropped_correction"
                _log(log, "drop_correction", target, reason)
            else:
                problems.append(
                    f"{where}: found {len(to_fix)} object(s) labelled {expect_label!r} near that box in "
                    f"image {image_id} (expected exactly 1). If you already removed it in Roboflow and "
                    f"re-ingested, delete this row.")
    return problems


def apply_exclusions(objs: list[dict], image_ids: set[str], exclusions: list[dict],
                     log: list) -> tuple[dict[str, str], list[str]]:
    """Mark every object of an excluded image. Returns ({image_id: reason}, problems)."""
    problems: list[str] = []
    excluded: dict[str, str] = {}
    for number, e in enumerate(exclusions, start=2):
        image_id = (e.get("image_id") or "").strip()
        if image_id not in image_ids:
            problems.append(f"image_exclusions.csv row {number}: image id {image_id!r} is not in the dataset")
            continue
        excluded[image_id] = (e.get("reason") or "").strip()
        log.append({"action": "exclude_image", "image_id": image_id, "image_name": "",
                    "obj_index": "", "detail": excluded[image_id]})
    for o in objs:
        if o["image_id"] in excluded and o["status"] == "kept":
            o["status"] = "excluded_image"
    return excluded, problems


def drop_redundant(objs: list[dict], iou_threshold: float, log: list) -> None:
    """Same image, same class, boxes overlapping >= threshold: keep the first, drop the rest."""
    kept_by_image: dict[str, list[dict]] = defaultdict(list)
    for o in sorted(objs, key=lambda o: (o["image_id"], int(o["obj_index"]))):
        if o["status"] != "kept":
            continue
        earlier = kept_by_image[o["image_id"]]
        for k in earlier:
            if k["label"] != o["label"]:
                continue
            overlap = iou(row_box(k), row_box(o))
            if overlap >= iou_threshold:
                o["status"] = "dropped_redundant"
                _log(log, "drop_redundant", o,
                     f"same class as object {k['obj_index']} with IoU {overlap:.3f}")
                break
        else:
            earlier.append(o)


def curate(object_rows: list[dict], image_rows: list[dict], corrections: list[dict],
           exclusions: list[dict], class_names: dict[int, str], tol: float,
           redundant_iou: float) -> dict:
    """Run the three steps on copies of the rows. Returns objects, log, problems, images."""
    class_ids = {name: int(cid) for cid, name in class_names.items()}
    objs = [dict(r, label_original=r["label"], status="kept") for r in object_rows]
    log: list[dict] = []
    problems = apply_corrections(objs, corrections, class_ids, tol, log)
    excluded, more = apply_exclusions(objs, {r["image_id"] for r in image_rows}, exclusions, log)
    problems += more
    drop_redundant(objs, redundant_iou, log)

    kept = [o for o in objs if o["status"] == "kept"]
    kept_count = Counter(o["image_id"] for o in kept)
    images = [{"image_id": r["image_id"], "image_name": r.get("image_name", ""),
               "included": r["image_id"] not in excluded,
               "exclusion_reason": excluded.get(r["image_id"], ""),
               "n_objects_kept": kept_count.get(r["image_id"], 0)} for r in image_rows]
    return {"objects": objs, "log": log, "problems": problems, "images": images, "excluded": excluded}


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ccfg, paths = cfg["curation"], cfg["paths"]
    validated = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    class_names = {int(k): v for k, v in cfg["class_names"].items()}

    for needed in ("objects.csv", "images.csv"):
        if not (validated / needed).is_file():
            print(f"ERROR: {needed} not found. Run src.validation.run_validation first.")
            return 1
    try:
        objects = read_rows(validated / "objects.csv", OBJECT_COLUMNS)
        images = read_rows(validated / "images.csv", ["image_id", "image_name"])
        corrections = read_rows(resolve(ccfg["corrections_file"]), CORRECTION_COLUMNS)
        exclusions = read_rows(resolve(ccfg["exclusions_file"]), EXCLUSION_COLUMNS)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    result = curate(objects, images, corrections, exclusions, class_names,
                    float(ccfg["correction_box_tolerance_px"]), float(ccfg["redundant_iou"]))
    if result["problems"]:
        print("ERROR: the curation inputs do not fit the data. Nothing was written.")
        for problem in result["problems"]:
            print("  -", problem)
        return 1

    objs = result["objects"]
    kept = [o for o in objs if o["status"] == "kept"]
    write_csv(validated / "labels_curated.csv", kept, CURATED_COLUMNS)
    write_csv(validated / "images_curated.csv", result["images"], IMAGE_COLUMNS)
    write_csv(validated / "curation_log.csv", result["log"], LOG_COLUMNS)

    per_class = {}
    for label in class_names.values():
        rows = [o for o in kept if o["label"] == label]
        per_class[label] = {"objects": len(rows), "images": len({o["image_id"] for o in rows})}
    included = [i for i in result["images"] if i["included"]]
    report = {
        "generated_utc": utc_now(), **git_info(),
        "objects_in": len(objs), "objects_kept": len(kept),
        "object_status": dict(Counter(o["status"] for o in objs)),
        "actions": dict(Counter(entry["action"] for entry in result["log"])),
        "images_in": len(result["images"]), "images_included": len(included),
        "images_excluded": {k: v for k, v in result["excluded"].items()},
        "included_images_without_objects": [i["image_id"] for i in included if i["n_objects_kept"] == 0],
        "kept_per_class": per_class,
        "parameters": {"redundant_iou": ccfg["redundant_iou"],
                       "correction_box_tolerance_px": ccfg["correction_box_tolerance_px"]},
    }
    write_text_atomic(reports_dir / "curation_report.json", json.dumps(report, indent=2))

    print("=== Curation summary ===")
    print(f"Objects in / kept        : {len(objs)} / {len(kept)}")
    print(f"Object status            : {report['object_status']}")
    print(f"Actions logged           : {report['actions']}")
    print(f"Images in / included     : {len(result['images'])} / {len(included)}")
    print(f"Kept per class           : {per_class}")
    if report["included_images_without_objects"]:
        print(f"WARNING: included images with no kept object: {report['included_images_without_objects']}")
    print(f"Files                    : {validated / 'labels_curated.csv'} (+ images_curated.csv, curation_log.csv)")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the curated label table")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))