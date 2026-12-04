"""Bias and shortcut checks: could a model learn "where the picture came from"
(or "how big the sign is") instead of reflectivity?

Reads data/validated/images.csv and labels_curated.csv (written by run_validation).
Writes artifacts/reports/bias_report.json and bias_report.md. Changes no data.

"Source family" is a HEURISTIC based on file-name patterns in the config.
It is a clue about origin, not verified provenance.

The "shortcut" accuracies are measured on the SAME data (in-sample), so they are
optimistic. They show how much a shortcut COULD help, not what a model would score.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic


def compile_families(entries: list[dict]) -> list[tuple[str, re.Pattern]]:
    return [(e["name"], re.compile(e["regex"])) for e in entries]


def classify_family(name: str, families) -> str:
    """First matching pattern wins; anything else is 'other'."""
    for family, pattern in families:
        if pattern.search(name):
            return family
    return "other"


def size_bucket(width: int, height: int, square_px: int, mp_edges) -> str:
    if (width, height) == (square_px, square_px):
        return f"exactly_{square_px}x{square_px}"
    megapixels = width * height / 1e6
    low, high = mp_edges
    if megapixels < low:
        return f"<{low:g}MP"
    if megapixels < high:
        return f"{low:g}-{high:g}MP"
    return f">={high:g}MP"


def area_bin(ratio: float, edges) -> str:
    previous = None
    for edge in edges:
        if ratio < edge:
            return f"<{edge:g}" if previous is None else f"{previous:g}-{edge:g}"
        previous = edge
    return f">={edges[-1]:g}"


def shortcut_baseline(items) -> dict:
    """items = list of (feature_value, label).

    For every feature value, predict its majority label, then measure how often that
    is right. 'no information' (one single value) gives the plain majority-class score.
    """
    cells = defaultdict(Counter)
    for key, label in items:
        cells[key][label] += 1
    totals, correct = Counter(), Counter()
    for counter in cells.values():
        prediction = max(sorted(counter), key=lambda lab: counter[lab])
        for label, n in counter.items():
            totals[label] += n
            if label == prediction:
                correct[label] += n
    n_all = sum(totals.values())
    recalls = {lab: correct[lab] / totals[lab] for lab in totals}
    return {
        "accuracy": round(sum(correct.values()) / n_all, 4) if n_all else None,
        "balanced_accuracy": round(sum(recalls.values()) / len(recalls), 4) if recalls else None,
        "recall_per_class": {k: round(v, 4) for k, v in sorted(recalls.items())},
        "n_cells": len(cells),
    }


def count_table(rows: list[dict], key: str, labels: list[str], positive: str) -> list[dict]:
    cells = defaultdict(Counter)
    areas = defaultdict(list)
    for r in rows:
        cells[r[key]][r["label"]] += 1
        areas[(r[key], r["label"])].append(r["area_ratio"])
    table = []
    for value, counter in cells.items():
        total = sum(counter.values())
        entry = {key: value, "objects": total,
                 "share_positive": round(counter[positive] / total, 3)}
        for label in labels:
            entry[f"{label}_objects"] = counter[label]
            values = areas.get((value, label))
            entry[f"{label}_median_area"] = round(statistics.median(values), 4) if values else None
        table.append(entry)
    return sorted(table, key=lambda e: (-e["objects"], str(e[key])))


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def report_markdown(report: dict) -> str:
    labels, positive = report["labels"], report["positive_class"]
    out = ["# Bias and shortcut report", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (working tree changed: {report.get('git_dirty')})",
           f"- Objects analysed: {report['objects']}  |  positive class: {positive}", "",
           "Source families are guessed from file names. The shortcut scores below are measured on the same "
           "data (in-sample), so they are optimistic: they show how much a shortcut COULD help, not what a "
           "model would score. 'Many cells' means a feature has many values, which also inflates the score.", "",
           "## How well does one feature alone predict the class?", ""]
    out.append(_md_table(
        ["feature", "cells", "accuracy", "balanced accuracy", "recall per class"],
        [[name, b["n_cells"], b["accuracy"], b["balanced_accuracy"], b["recall_per_class"]]
         for name, b in report["shortcut_baselines"].items()]))
    for key, table in report["tables"].items():
        out += ["", f"## By {key}", ""]
        headers = [key, "objects"] + [f"{lab} objects" for lab in labels] + \
                  [f"share {positive}"] + [f"{lab} median area" for lab in labels]
        rows = []
        for e in table:
            rows.append([e[key], e["objects"]] + [e[f"{lab}_objects"] for lab in labels] +
                        [e["share_positive"]] + [e[f"{lab}_median_area"] for lab in labels])
        out.append(_md_table(headers, rows))
    out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    paths, bcfg = cfg["paths"], cfg["bias"]
    validated_dir = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    for needed in ("images.csv", "labels_curated.csv"):
        if not (validated_dir / needed).is_file():
            print(f"ERROR: {needed} not found. Run src.validation.curate first.")
            return 1

    labels = [cfg["class_names"][k] for k in sorted(cfg["class_names"])]
    positive = cfg["positive_class"]
    families = compile_families(cfg["source_families"])

    with open(validated_dir / "images.csv", newline="", encoding="utf-8") as fh:
        images = {r["image_id"]: r for r in csv.DictReader(fh)}
    with open(validated_dir / "labels_curated.csv", newline="", encoding="utf-8") as fh:
        objects = list(csv.DictReader(fh))

    rows = []
    for o in objects:
        img = images[o["image_id"]]
        ratio = float(o["area_ratio"])
        row = {
            "label": o["label"], "area_ratio": ratio,
            "source_family": classify_family(o["image_name"], families),
            "image_size_bucket": size_bucket(int(float(img["upright_w"])), int(float(img["upright_h"])),
                                             bcfg["square_size_px"], bcfg["size_buckets_mp"]),
            "file_format": img["format"],
            "box_area_bin": area_bin(ratio, bcfg["area_bins"]),
        }
        row["source_family+box_area_bin"] = f"{row['source_family']}|{row['box_area_bin']}"
        rows.append(row)

    tables = {key: count_table(rows, key, labels, positive)
              for key in ("source_family", "image_size_bucket", "file_format", "box_area_bin")}
    baselines = {"no information (majority class)": shortcut_baseline([("all", r["label"]) for r in rows])}
    for feature in ("source_family", "image_size_bucket", "file_format", "box_area_bin",
                    "source_family+box_area_bin"):
        baselines[feature] = shortcut_baseline([(r[feature], r["label"]) for r in rows])

    report = {"generated_utc": utc_now(), **git_info(), "objects": len(rows),
              "labels": labels, "positive_class": positive,
              "shortcut_baselines": baselines, "tables": tables}
    write_text_atomic(reports_dir / "bias_report.json", json.dumps(report, indent=2))
    write_text_atomic(reports_dir / "bias_report.md", report_markdown(report))

    print("=== Shortcut baselines (in-sample, optimistic) ===")
    for name, b in baselines.items():
        print(f"{name:34s} cells={b['n_cells']:3d}  acc={b['accuracy']}  balanced={b['balanced_accuracy']}  "
              f"recall={b['recall_per_class']}")
    print("\n=== By source family ===")
    print(f"{'family':16s}{'objects':>8s}{'NR':>6s}{'R':>6s}{'NR share':>10s}{'NR med':>9s}{'R med':>9s}")
    for e in tables["source_family"]:
        print(f"{e['source_family']:16s}{e['objects']:8d}{e['Non-Reflective_objects']:6d}"
              f"{e['Reflective_objects']:6d}{e['share_positive']:10.2f}"
              f"{str(e['Non-Reflective_median_area']):>9s}{str(e['Reflective_median_area']):>9s}")
    print(f"\nReport: {reports_dir / 'bias_report.md'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bias and shortcut checks")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))