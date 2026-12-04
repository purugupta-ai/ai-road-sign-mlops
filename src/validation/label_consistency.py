"""Label consistency between look-alike images (near-duplicate copies of one scene).

For every near-duplicate pair within consistency_max_bits, the CURATED objects of both copies
are matched by position (boxes are normalised by image size, and mirrored first when the pair
was found as a flipped copy). Then:
  * class_conflict : two matched objects carry different classes     -> CRITICAL (exit code 1)
  * unmatched      : an object in one copy has no counterpart in the other -> WARNING
                     (the other copy may lack a label, or may be cropped differently)

Reads data/validated/labels_curated.csv, images_curated.csv, near_duplicate_pairs.csv.
Writes data/validated/label_consistency.csv and artifacts/reports/label_consistency_report.json.

    python -m src.validation.label_consistency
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

MIRROR = {"identity": (False, False), "hflip": (True, False),
          "vflip": (False, True), "rot180": (True, True)}
SEVERITY = {"class_conflict": "CRITICAL", "unmatched_in_b": "WARNING", "unmatched_in_a": "WARNING"}
OUT_COLUMNS = ["severity", "kind", "distance", "variant", "iou", "image_id_a", "name_a", "obj_a",
               "label_a", "image_id_b", "name_b", "obj_b", "label_b"]


def norm_box(row: dict, flip_x: bool = False, flip_y: bool = False):
    """Box as fractions of the image size, optionally mirrored."""
    w, h = float(row["img_w"]), float(row["img_h"])
    x0, y0 = float(row["x_min"]) / w, float(row["y_min"]) / h
    x1, y1 = float(row["x_max"]) / w, float(row["y_max"]) / h
    if flip_x:
        x0, x1 = 1.0 - x1, 1.0 - x0
    if flip_y:
        y0, y1 = 1.0 - y1, 1.0 - y0
    return (x0, y0, x1, y1)


def compare_pair(objs_a: list[dict], objs_b: list[dict], variant: str, match_iou: float) -> list[dict]:
    """Compare the objects of two copies of one scene. Returns a list of findings."""
    flip_x, flip_y = MIRROR.get(variant, (False, False))
    boxes_a = [norm_box(o) for o in objs_a]
    boxes_b = [norm_box(o, flip_x, flip_y) for o in objs_b]

    scored = []
    for i, box_a in enumerate(boxes_a):
        for j, box_b in enumerate(boxes_b):
            score = iou(box_a, box_b)
            if score >= match_iou:
                scored.append((score, i, j))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))     # best overlap first, ties by position

    used_a, used_b, findings = set(), set(), []
    for score, i, j in scored:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        if objs_a[i]["label"] != objs_b[j]["label"]:
            findings.append({"kind": "class_conflict", "a": objs_a[i], "b": objs_b[j], "iou": round(score, 3)})
    for i, o in enumerate(objs_a):
        if i not in used_a:
            findings.append({"kind": "unmatched_in_b", "a": o, "b": None, "iou": ""})
    for j, o in enumerate(objs_b):
        if j not in used_b:
            findings.append({"kind": "unmatched_in_a", "a": None, "b": o, "iou": ""})
    return findings


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ccfg, paths = cfg["curation"], cfg["paths"]
    validated = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    for needed in ("labels_curated.csv", "images_curated.csv", "near_duplicate_pairs.csv"):
        if not (validated / needed).is_file():
            print(f"ERROR: {needed} not found. Run the earlier stages first.")
            return 1

    max_bits = int(ccfg["consistency_max_bits"])
    match_iou = float(ccfg["consistency_match_iou"])
    included = {r["image_id"] for r in _read(validated / "images_curated.csv") if r["included"] == "True"}
    by_image = defaultdict(list)
    for r in _read(validated / "labels_curated.csv"):
        by_image[r["image_id"]].append(r)
    for rows in by_image.values():
        rows.sort(key=lambda r: int(r["obj_index"]))

    out_rows, counts = [], Counter()
    compared = with_findings = 0
    for p in _read(validated / "near_duplicate_pairs.csv"):
        if int(p["distance"]) > max_bits:
            continue
        a, b = p["image_id_a"], p["image_id_b"]
        if a not in included or b not in included:
            continue
        compared += 1
        found = compare_pair(by_image.get(a, []), by_image.get(b, []), p["matched_variant"], match_iou)
        with_findings += 1 if found else 0
        for f in found:
            oa, ob = f["a"], f["b"]
            counts[f["kind"]] += 1
            out_rows.append({
                "severity": SEVERITY[f["kind"]], "kind": f["kind"], "distance": p["distance"],
                "variant": p["matched_variant"], "iou": f["iou"],
                "image_id_a": a, "name_a": p["name_a"],
                "obj_a": oa["obj_index"] if oa else "", "label_a": oa["label"] if oa else "",
                "image_id_b": b, "name_b": p["name_b"],
                "obj_b": ob["obj_index"] if ob else "", "label_b": ob["label"] if ob else ""})

    write_csv(validated / "label_consistency.csv", out_rows, OUT_COLUMNS)
    report = {"generated_utc": utc_now(), **git_info(),
              "parameters": {"max_bits": max_bits, "match_iou": match_iou},
              "pairs_compared": compared, "pairs_with_findings": with_findings,
              "findings": dict(counts)}
    write_text_atomic(reports_dir / "label_consistency_report.json", json.dumps(report, indent=2))

    print("=== Label consistency between look-alike copies ===")
    print(f"Pairs compared (<= {max_bits} bits, both images included): {compared}")
    print(f"Pairs with at least one finding: {with_findings}")
    print(f"Findings: {dict(counts) or 'none'}")
    for kind in ("class_conflict", "unmatched_in_b", "unmatched_in_a"):
        shown = [r for r in out_rows if r["kind"] == kind][:12]
        if shown:
            print(f"\n{kind} (first {len(shown)}):")
            for r in shown:
                print(f"  d={r['distance']:>2s} {r['variant']:8s} A: {r['name_a'][:26]:26s} obj {r['obj_a']:>1s} {r['label_a']:14s}"
                      f" | B: {r['name_b'][:26]:26s} obj {r['obj_b']:>1s} {r['label_b']}")
    print(f"\nDetails: {validated / 'label_consistency.csv'}")
    return 1 if counts["class_conflict"] else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check label consistency between look-alike copies")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))