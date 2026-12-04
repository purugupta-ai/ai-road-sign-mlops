"""Report per data batch: what did each source add, and does it look like the rest?

A batch is one import (the original Roboflow project is the batch "roboflow"). For every batch the
report shows how many images and objects it has, the class mix, how many images have black bars,
typical image and object size, which split its images went to, and how many of its images are
look-alikes of images from OTHER batches (those are kept in the same split by the split stage).
It also raises flags when a batch differs a lot from the rest, because that is where a model
trained on the old data may fail, and where shortcuts hide.

Reads : data/raw manifests, data/validated (images_curated, labels_curated, letterbox,
        near_duplicate_pairs), data/splits/split_assignments.csv
Writes: artifacts/reports/batches_report.md and .json

    python -m src.validation.batches_report
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.raw_integrity import load_manifest

SPLIT_NAMES = ("train", "val", "test", "excluded")


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def flags_for(batch: dict, rest: dict, positive: str, gap: float, min_images: int) -> list[str]:
    """Plain-language warnings when a batch differs from everything else."""
    flags = []
    if batch["images"] < min_images:
        flags.append(f"only {batch['images']} images: too few to judge")
        return flags
    share, rest_share = batch["positive_share"], rest["positive_share"]
    if share is not None and rest_share is not None and abs(share - rest_share) > gap:
        flags.append(f"{positive} share {share:.0%} vs {rest_share:.0%} in the other batches")
    if batch["padded_share"] is not None and rest["padded_share"] is not None \
            and abs(batch["padded_share"] - rest["padded_share"]) > gap:
        flags.append(f"padded images {batch['padded_share']:.0%} vs {rest['padded_share']:.0%}")
    for key, label in (("median_megapixels", "image size (MP)"), ("median_area_ratio", "object size (share of image)")):
        a, b = batch[key], rest[key]
        if a and b and (a / b > 2 or b / a > 2):
            flags.append(f"typical {label}: {a} vs {b} in the other batches")
    if batch["near_duplicates_of_other_batches"]:
        flags.append(f"{batch['near_duplicates_of_other_batches']} images look like images of other batches")
    return flags


def summarise(ids: set[str], ctx: dict, positive: str) -> dict:
    objects = [o for i in ids for o in ctx["objects"].get(i, [])]
    included = [i for i in ids if ctx["included"].get(i)]
    classes = Counter(o["label"] for o in objects)
    padded = [ctx["padded"].get(i) for i in included if i in ctx["padded"]]
    return {
        "images": len(ids), "included": len(included),
        "objects": dict(classes), "positive_share": (classes[positive] / sum(classes.values())) if classes else None,
        "padded_share": (sum(1 for p in padded if p) / len(padded)) if padded else None,
        "median_megapixels": median([ctx["megapixels"][i] for i in ids if i in ctx["megapixels"]]),
        "median_area_ratio": median([float(o["area_ratio"]) for o in objects if o.get("area_ratio")]),
        "splits": dict(Counter(ctx["split"].get(i, "not assigned") for i in ids)),
        "near_duplicates_of_other_batches": 0,
    }


def build_report(manifest: list[dict], ctx: dict, pairs: list[tuple], max_bits: int, positive: str,
                 gap: float, min_images: int) -> dict:
    batch_of = {r["image_id"]: r.get("batch_id") or "roboflow" for r in manifest}
    source_of = {r["batch_id"] if r.get("batch_id") else "roboflow": r.get("source") or "roboflow" for r in manifest}
    ids_by_batch: dict[str, set[str]] = defaultdict(set)
    for image_id, batch in batch_of.items():
        ids_by_batch[batch].add(image_id)

    cross = defaultdict(set)
    for a, b, distance in pairs:
        if distance <= max_bits and a in batch_of and b in batch_of and batch_of[a] != batch_of[b]:
            cross[batch_of[a]].add(a)
            cross[batch_of[b]].add(b)

    batches = {}
    for batch, ids in sorted(ids_by_batch.items()):
        info = summarise(ids, ctx, positive)
        info["source"] = source_of.get(batch, "")
        info["near_duplicates_of_other_batches"] = len(cross.get(batch, ()))
        batches[batch] = info
    for batch, info in batches.items():
        rest_ids = set(batch_of) - ids_by_batch[batch]
        rest = summarise(rest_ids, ctx, positive) if rest_ids else {"positive_share": None, "padded_share": None,
                                                                      "median_megapixels": None, "median_area_ratio": None}
        info["flags"] = flags_for(info, rest, positive, gap, min_images) if rest_ids else []
    return batches


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def report_markdown(report: dict) -> str:
    labels = report["labels"]
    out = ["# Data batches", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (code changed since commit: {report.get('git_dirty')})", "",
           "Each import is a batch; the original Roboflow project is the batch `roboflow`. "
           "Flags mark batches that differ strongly from the rest.", "", "## Overview", ""]
    rows = []
    for batch, b in report["batches"].items():
        share = "-" if b["positive_share"] is None else f"{b['positive_share']:.0%}"
        padded = "-" if b["padded_share"] is None else f"{b['padded_share']:.0%}"
        rows.append([batch, b["source"], b["images"], b["included"]] + [b["objects"].get(l, 0) for l in labels]
                    + [share, padded, b["median_megapixels"], b["median_area_ratio"],
                       ", ".join(f"{s} {b['splits'][s]}" for s in SPLIT_NAMES if s in b["splits"])])
    out.append(md_table(["batch", "source", "images", "used"] + [f"{l}" for l in labels]
                        + [f"{report['positive_class']} share", "padded", "median MP", "median object size", "splits"], rows))
    out += ["", "## Flags", ""]
    flagged = [(batch, f) for batch, b in report["batches"].items() for f in b["flags"]]
    out += [f"- **{batch}**: {flag}" for batch, flag in flagged] or ["None."]
    out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    bcfg, paths = cfg["batches"], cfg["paths"]
    raw_dir, validated = resolve(paths["raw_dir"]), resolve(paths["validated_dir"])
    split_path = resolve(cfg["split"]["out_dir"]) / "split_assignments.csv"
    reports_dir = resolve(paths["reports_dir"])
    for needed in (validated / "images_curated.csv", validated / "labels_curated.csv", split_path):
        if not needed.is_file():
            print(f"ERROR: {needed} not found. Run the earlier stages first.")
            return 1

    manifest = load_manifest(raw_dir)
    megapixels = {}
    for r in manifest:
        try:
            megapixels[r["image_id"]] = int(r["api_width"]) * int(r["api_height"]) / 1e6
        except (KeyError, ValueError):
            pass
    objects: dict[str, list[dict]] = defaultdict(list)
    for o in read_rows(validated / "labels_curated.csv"):
        objects[o["image_id"]].append(o)
    ctx = {
        "objects": objects, "megapixels": megapixels,
        "included": {r["image_id"]: r["included"] == "True" for r in read_rows(validated / "images_curated.csv")},
        "padded": {r["image_id"]: r["letterboxed"] == "True" for r in read_rows(validated / "letterbox.csv")},
        "split": {r["image_id"]: r["split"] for r in read_rows(split_path)},
    }
    pairs = [(r["image_id_a"], r["image_id_b"], int(r["distance"]))
             for r in read_rows(validated / "near_duplicate_pairs.csv")]
    positive = cfg["positive_class"]
    labels = [cfg["class_names"][k] for k in sorted(cfg["class_names"])]
    batches = build_report(manifest, ctx, pairs, int(cfg["split"]["group_max_bits"]), positive,
                           float(bcfg["share_gap"]), int(bcfg["min_images"]))
    report = {"generated_utc": utc_now(), **git_info(), "labels": labels, "positive_class": positive,
              "parameters": dict(bcfg), "batches": batches}
    write_text_atomic(reports_dir / "batches_report.json", json.dumps(report, indent=2))
    write_text_atomic(reports_dir / "batches_report.md", report_markdown(report))

    print("=== Data batches ===")
    for batch, b in batches.items():
        share = "-" if b["positive_share"] is None else f"{b['positive_share']:.0%}"
        print(f"{batch:24s} source={b['source']:14s} images={b['images']:5d} {positive}={share:>4s} splits={b['splits']}")
        for flag in b["flags"]:
            print(f"    FLAG: {flag}")
    print(f"Report: {reports_dir / 'batches_report.md'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Report per data batch")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
