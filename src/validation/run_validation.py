"""Validation stage: one command, pass/fail exit code.

    python -m src.validation.run_validation
    python -m src.validation.run_validation --no-checksums    (quicker, less strict)

Reads data/raw (never modifies it). Writes:
    data/validated/images.csv, objects.csv, issues.csv
    artifacts/reports/data_quality_report.json and .md
Exit code 0 = no CRITICAL issue, 1 = at least one CRITICAL issue (pipeline must stop).
"""
from __future__ import annotations

import argparse
import json
import sys

from src.validation.annotations import check_duplicate_objects, parse_image
from src.validation.common import git_info, load_config, resolve, utc_now
from src.validation.image_checks import check_image_frame
from src.validation.issues import CRITICAL, WARNING, IssueLog
from src.validation.raw_integrity import check_raw_integrity, load_manifest
from src.validation.report import build_report, compute_stats, write_csv, write_reports

IMAGE_COLUMNS = ["image_id", "image_name", "saved_filename", "format", "mode", "file_w", "file_h",
                 "exif_orientation", "needs_transpose", "upright_w", "upright_h", "api_w", "api_h",
                 "frame_ok", "megapixels", "n_objects"]
OBJECT_COLUMNS = ["image_id", "image_name", "obj_index", "label", "class_id", "kind", "n_points",
                  "img_w", "img_h", "x_min", "y_min", "x_max", "y_max", "box_w", "box_h",
                  "area_ratio", "polygon_area", "fill_ratio", "api_box_max_diff", "clipped_px",
                  "confidence_raw"]
ISSUE_COLUMNS = ["severity", "check", "image_id", "detail"]


def _object_row(o) -> dict:
    return {
        "image_id": o.image_id, "image_name": o.image_name, "obj_index": o.obj_index,
        "label": o.label, "class_id": o.class_id, "kind": o.kind, "n_points": o.n_points,
        "img_w": o.img_w, "img_h": o.img_h,
        "x_min": round(o.x_min, 3), "y_min": round(o.y_min, 3),
        "x_max": round(o.x_max, 3), "y_max": round(o.y_max, 3),
        "box_w": round(o.box_w, 3), "box_h": round(o.box_h, 3),
        "area_ratio": round(o.area_ratio, 6), "polygon_area": round(o.polygon_area, 3),
        "fill_ratio": round(o.fill_ratio, 4),
        "api_box_max_diff": "" if o.api_box_max_diff is None else round(o.api_box_max_diff, 4),
        "clipped_px": round(o.clipped_px, 3), "confidence_raw": o.confidence_raw,
    }


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    vcfg, paths = cfg["validation"], cfg["paths"]
    raw_dir = resolve(paths["raw_dir"])
    validated_dir = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    log = IssueLog()

    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    class_ids = {name: cid for cid, name in class_names.items()}
    if set(class_ids) != set(cfg["expected_classes"]):
        log.add("config_class_mismatch", CRITICAL, "", "class_names and expected_classes disagree")

    try:
        rows = load_manifest(raw_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}. Run the ingestion stage first.")
        return 1

    verify = bool(vcfg["verify_checksums"]) and not args.no_checksums
    print(f"Checking raw integrity of {len(rows)} images (checksums: {'on' if verify else 'off'}) ...")
    integrity = check_raw_integrity(raw_dir, paths["images_subdir"], paths["annotations_subdir"],
                                    rows, verify, log)

    image_rows, objects = [], []
    ann_dir = raw_dir / paths["annotations_subdir"]
    for row in rows:
        try:
            image = json.loads((ann_dir / row["annotation_file"]).read_text(encoding="utf-8"))["image"]
        except (OSError, ValueError, KeyError):
            continue    # already reported as CRITICAL by the integrity check
        image_row = check_image_frame(row, image, vcfg, log)
        parsed = parse_image(image, class_ids, vcfg, log)
        check_duplicate_objects(parsed, vcfg, log)
        image_row["n_objects"] = len(parsed)
        image_rows.append(image_row)
        objects.extend(parsed)

    stats = compute_stats(image_rows, objects, vcfg)
    meta = {"generated_utc": utc_now(), **git_info()}
    report = build_report(meta, integrity, log, stats, vcfg)

    write_csv(validated_dir / "images.csv", image_rows, IMAGE_COLUMNS)
    write_csv(validated_dir / "objects.csv", [_object_row(o) for o in objects], OBJECT_COLUMNS)
    write_csv(validated_dir / "issues.csv",
              [{"severity": i.severity, "check": i.check, "image_id": i.image_id, "detail": i.detail}
               for i in log.items], ISSUE_COLUMNS)
    json_path, md_path = write_reports(report, reports_dir)

    print(f"\n=== Validation verdict: {report['verdict']} ===")
    print(f"Issues: CRITICAL {report['issue_totals'][CRITICAL]} | "
          f"WARNING {report['issue_totals'][WARNING]} | INFO {report['issue_totals']['INFO']}")
    for check, counts in report["issues_by_check"].items():
        print(f"  {check:40s} C={counts[CRITICAL]:<4d} W={counts[WARNING]:<4d} I={counts['INFO']:<4d}")
    print("Objects per class:", {c: v["objects"] for c, v in stats["classes"].items()})
    print("Images per class :", {c: v["images"] for c, v in stats["classes"].items()})
    print(f"Fingerprint      : {integrity['dataset_fingerprint']}")
    print(f"Report           : {md_path}")
    shown = [i for i in log.items if i.severity == CRITICAL][:15]
    if shown:
        print("\nFirst CRITICAL issues:")
        for i in shown:
            print(f"  [{i.check}] {i.detail}")
    return 1 if log.has_critical else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate the raw dataset")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--no-checksums", action="store_true", help="skip re-hashing the image files")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))