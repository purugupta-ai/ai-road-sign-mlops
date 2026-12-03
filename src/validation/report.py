"""Statistics and report writing for the validation stage."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.validation.common import write_text_atomic
from src.validation.issues import CRITICAL, INFO, WARNING, IssueLog


def _q(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(round(q * (len(sorted_values) - 1)))]


def summarize(values) -> dict:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {}
    return {"n": len(vals), "min": round(vals[0], 3), "p10": round(_q(vals, 0.10), 3),
            "median": round(_q(vals, 0.50), 3), "p90": round(_q(vals, 0.90), 3),
            "max": round(vals[-1], 3), "mean": round(sum(vals) / len(vals), 3)}


def compute_stats(image_rows: list[dict], objects: list, vcfg: dict) -> dict:
    labels = sorted({o.label for o in objects})
    images_with = defaultdict(set)
    labels_per_image = defaultdict(set)
    for o in objects:
        images_with[o.label].add(o.image_id)
        labels_per_image[o.image_id].add(o.label)

    classes = {}
    for label in labels:
        objs = [o for o in objects if o.label == label]
        classes[label] = {
            "images": len(images_with[label]), "objects": len(objs),
            "kinds": dict(Counter(o.kind for o in objs)),
            "box_area_ratio": summarize([o.area_ratio for o in objs]),
            "box_min_side_px": summarize([min(o.box_w, o.box_h) for o in objs]),
            "polygon_fill_ratio": summarize([o.fill_ratio for o in objs if o.kind == "polygon"]),
        }

    px = vcfg["small_object_px"]
    small = {}
    for size in vcfg["reference_imgsz"]:
        sides = [min(o.box_w, o.box_h) * size / max(o.img_w, o.img_h) for o in objects]
        small[str(size)] = {"total_objects": len(sides),
                            f"min_side_below_{px}px": sum(s < px for s in sides),
                            "min_side_below_4px": sum(s < 4 for s in sides)}

    diffs = [o.api_box_max_diff for o in objects if o.api_box_max_diff is not None]
    return {
        "images": {
            "count": len(image_rows),
            "formats": dict(Counter(str(r["format"]) for r in image_rows)),
            "modes": dict(Counter(str(r["mode"]) for r in image_rows)),
            "upright_width": summarize([r["upright_w"] for r in image_rows]),
            "upright_height": summarize([r["upright_h"] for r in image_rows]),
            "megapixels": summarize([r["megapixels"] for r in image_rows]),
            "exif_transpose_required": sum(1 for r in image_rows if r["needs_transpose"]),
            "frame_ok": sum(1 for r in image_rows if r["frame_ok"]),
            "objects_per_image": {str(k): v for k, v in sorted(Counter(r["n_objects"] for r in image_rows).items())},
        },
        "classes": classes,
        "objects_total": len(objects),
        "images_with_more_than_one_class": sum(1 for s in labels_per_image.values() if len(s) > 1),
        "small_objects_at_reference_sizes": small,
        "box_vs_roboflow": {"objects_compared": len(diffs),
                            "max_difference_px": round(max(diffs), 4) if diffs else None,
                            "over_tolerance": sum(d > vcfg["api_box_tolerance_px"] for d in diffs)},
        "boxes_clipped_to_image": sum(1 for o in objects if o.clipped_px > 0),
        "objects_with_confidence_value": sum(1 for o in objects if o.confidence_raw),
        "rectangles_with_blank_confidence": sum(1 for o in objects if o.kind == "rectangle" and not o.confidence_raw),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def build_report(meta: dict, integrity: dict, log: IssueLog, stats: dict, vcfg: dict) -> dict:
    examples: dict[str, list] = defaultdict(list)
    for issue in log.items:
        if len(examples[issue.check]) < 5:
            examples[issue.check].append({"severity": issue.severity, "image_id": issue.image_id,
                                          "detail": issue.detail})
    verdict = "FAIL" if log.has_critical else "PASS"
    return {
        **meta, "verdict": verdict,
        "issue_totals": {s: log.count(s) for s in (CRITICAL, WARNING, INFO)},
        "issues_by_check": log.summary(), "issue_examples": dict(examples),
        "raw_integrity": integrity, "stats": stats, "thresholds": vcfg,
    }


def report_markdown(report: dict) -> str:
    st = report["stats"]
    out = ["# Data quality report", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (working tree changed: {report.get('git_dirty')})",
           f"- **Verdict: {report['verdict']}**  "
           f"(CRITICAL {report['issue_totals'][CRITICAL]}, WARNING {report['issue_totals'][WARNING]}, "
           f"INFO {report['issue_totals'][INFO]})",
           f"- Dataset fingerprint: `{report['raw_integrity']['dataset_fingerprint']}`",
           f"- Checksums re-verified: {report['raw_integrity']['checksums_verified']}", "",
           "## Issues by check", ""]
    out.append(_table(["check", "CRITICAL", "WARNING", "INFO"],
                      [[c, v[CRITICAL], v[WARNING], v[INFO]] for c, v in report["issues_by_check"].items()]))
    out += ["", "## Classes", ""]
    out.append(_table(["class", "images", "objects", "kinds"],
                      [[c, v["images"], v["objects"], v["kinds"]] for c, v in st["classes"].items()]))
    out += ["", f"Images containing more than one class: {st['images_with_more_than_one_class']}", "",
            "## Images", ""]
    im = st["images"]
    out.append(_table(["measure", "value"], [
        ["images", im["count"]], ["formats", im["formats"]], ["modes", im["modes"]],
        ["upright width (min/median/max)", f"{im['upright_width'].get('min')} / {im['upright_width'].get('median')} / {im['upright_width'].get('max')}"],
        ["upright height (min/median/max)", f"{im['upright_height'].get('min')} / {im['upright_height'].get('median')} / {im['upright_height'].get('max')}"],
        ["megapixels (min/median/max)", f"{im['megapixels'].get('min')} / {im['megapixels'].get('median')} / {im['megapixels'].get('max')}"],
        ["EXIF rotation needed", im["exif_transpose_required"]],
        ["annotation frame matches upright image", f"{im['frame_ok']} of {im['count']}"],
        ["objects per image", im["objects_per_image"]]]))
    out += ["", "## Object size (box area as a share of the image)", ""]
    out.append(_table(["class", "min", "p10", "median", "p90", "max"],
                      [[c, v["box_area_ratio"].get("min"), v["box_area_ratio"].get("p10"),
                        v["box_area_ratio"].get("median"), v["box_area_ratio"].get("p90"),
                        v["box_area_ratio"].get("max")] for c, v in st["classes"].items()]))
    out += ["", "## Small objects at reference training sizes", ""]
    out.append(_table(["image size", "total objects", "details"],
                      [[k, v["total_objects"], {a: b for a, b in v.items() if a != "total_objects"}]
                       for k, v in st["small_objects_at_reference_sizes"].items()]))
    out += ["", "## How loose are the derived boxes? (polygon area / box area)", ""]
    out.append(_table(["class", "min", "p10", "median", "p90"],
                      [[c, v["polygon_fill_ratio"].get("min"), v["polygon_fill_ratio"].get("p10"),
                        v["polygon_fill_ratio"].get("median"), v["polygon_fill_ratio"].get("p90")]
                       for c, v in st["classes"].items()]))
    bx = st["box_vs_roboflow"]
    out += ["", "## Other facts", "",
            f"- Derived boxes compared with Roboflow's: {bx['objects_compared']} objects, largest difference {bx['max_difference_px']} px, over tolerance: {bx['over_tolerance']}",
            f"- Boxes clipped to the image edge: {st['boxes_clipped_to_image']}",
            f"- Objects carrying a confidence value: {st['objects_with_confidence_value']}",
            f"- Rectangle objects with a blank confidence field: {st['rectangles_with_blank_confidence']}", ""]
    return "\n".join(out)


def write_reports(report: dict, reports_dir: Path) -> tuple[Path, Path]:
    json_path = reports_dir / "data_quality_report.json"
    md_path = reports_dir / "data_quality_report.md"
    write_text_atomic(json_path, json.dumps(report, indent=2))
    write_text_atomic(md_path, report_markdown(report))
    return json_path, md_path