"""Review list: images whose labels disagree with a look-alike copy.

Reads data/validated/label_consistency.csv (written by label_consistency) and writes
data/validated/label_review_candidates.csv, one row per image involved in a finding.
The split stage (Phase 4) uses this list to keep these images out of validation and test.

    python -m src.validation.review_candidates
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from src.validation.common import load_config, resolve
from src.validation.report import write_csv

COLUMNS = ["image_id", "image_name", "n_findings", "kinds", "partner_image_ids", "details"]


def build_candidates(findings: list[dict]) -> list[dict]:
    """One row per image that takes part in at least one finding."""
    per_image: dict[str, dict] = {}
    for f in findings:
        for side, other in (("a", "b"), ("b", "a")):
            image_id = f[f"image_id_{side}"]
            entry = per_image.setdefault(image_id, {"name": f[f"name_{side}"], "kinds": [],
                                                    "partners": set(), "details": []})
            entry["kinds"].append(f["kind"])
            entry["partners"].add(f[f"image_id_{other}"])
            own = f[f"obj_{side}"]
            entry["details"].append(
                f"{f['kind']}: this copy object {own if own != '' else 'none'} vs {f[f'name_{other}']}")
    rows = []
    for image_id in sorted(per_image):
        e = per_image[image_id]
        rows.append({"image_id": image_id, "image_name": e["name"], "n_findings": len(e["kinds"]),
                     "kinds": ";".join(f"{k}={n}" for k, n in sorted(Counter(e["kinds"]).items())),
                     "partner_image_ids": ";".join(sorted(e["partners"])),
                     "details": " | ".join(e["details"])})
    return rows


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    validated = resolve(cfg["paths"]["validated_dir"])
    source = validated / "label_consistency.csv"
    if not source.is_file():
        print("ERROR: label_consistency.csv not found. Run src.validation.label_consistency first.")
        return 1
    with open(source, newline="", encoding="utf-8-sig") as fh:
        findings = list(csv.DictReader(fh))
    rows = build_candidates(findings)
    write_csv(validated / "label_review_candidates.csv", rows, COLUMNS)
    print(f"Findings read: {len(findings)}  |  images on the review list: {len(rows)}")
    for r in rows:
        print(f"  {r['image_name'][:34]:34s} {r['image_id']}  {r['kinds']}")
    print(f"\nFile: {validated / 'label_review_candidates.csv'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the label review list")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))