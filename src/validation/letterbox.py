"""Letterbox / pillarbox measurement: how much of each image is solid black padding?

Why: many pictures were resized upstream and padded with black bars. If one class has
more padded pictures than the other, a model could learn "black bars" instead of
reflectivity. This stage measures it and compares it with the class.

How: each image is made upright (EXIF), shrunk to a small grey thumbnail, and rows and
columns are scanned from every edge inward. A row or column counts as "black" when its
brightest pixel is <= black_max_value. pad_fraction is the share of the image area taken
by such rows and columns.

Limits: transparent areas become white, so transparent padding is not detected. Only
black padding is measured. A very dark night photo can be flagged by mistake: check the
examples in the report with `python -m src.validation.show`.

    python -m src.validation.letterbox
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from src.validation.bias_checks import classify_family, compile_families, shortcut_baseline
from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.raw_integrity import load_manifest
from src.validation.report import write_csv

COLUMNS = ["image_id", "image_name", "pad_fraction", "left", "right", "top", "bottom",
           "letterboxed", "kind", "all_dark"]


def load_gray_thumb(path: Path, max_side: int) -> Image.Image:
    """Upright (EXIF applied) grey thumbnail; transparent pixels are placed on white."""
    with Image.open(path) as im:
        try:
            im.draft("RGB", (max_side * 4, max_side * 4))      # fast decode of big JPEGs
        except Exception:
            pass
        upright = ImageOps.exif_transpose(im)
        if upright.mode in ("RGBA", "LA") or (upright.mode == "P" and "transparency" in upright.info):
            rgba = upright.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            upright = Image.alpha_composite(background, rgba)
        gray = upright.convert("L")
    scale = max_side / max(gray.size)
    if scale < 1:
        size = (max(1, round(gray.width * scale)), max(1, round(gray.height * scale)))
        gray = gray.resize(size, Image.Resampling.BOX)
    return gray


def measure_bars(gray: Image.Image, black_max_value: int, min_pad_fraction: float) -> dict:
    """Measure black padding on each side (as fractions of the image) and the total padded area."""
    width, height = gray.size
    data = gray.tobytes()
    col_max = [0] * width
    row_max = []
    for y in range(height):
        row = data[y * width:(y + 1) * width]
        row_max.append(max(row))
        col_max = [a if a >= b else b for a, b in zip(col_max, row)]

    result = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0, "pad_fraction": 0.0,
              "letterboxed": False, "kind": "none", "all_dark": False}
    if max(row_max) <= black_max_value:           # an entirely dark picture: no bars can be defined
        result["all_dark"] = True
        return result

    def leading(values) -> int:
        count = 0
        for value in values:
            if value > black_max_value:
                break
            count += 1
        return count

    left, right = leading(col_max), leading(reversed(col_max))
    top, bottom = leading(row_max), leading(reversed(row_max))
    content = (width - left - right) * (height - top - bottom)
    pad = 1.0 - content / (width * height)
    side_bars = (left + right) / width >= 0.01
    top_bars = (top + bottom) / height >= 0.01
    flagged = pad >= min_pad_fraction
    kind = "none"
    if flagged:
        kind = "both" if (side_bars and top_bars) else ("pillarbox" if side_bars else "letterbox")
    result.update(left=left / width, right=right / width, top=top / height, bottom=bottom / height,
                  pad_fraction=pad, letterboxed=flagged, kind=kind)
    return result


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _share(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


def report_markdown(report: dict) -> str:
    out = ["# Letterbox (black bar) report", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (working tree changed: {report.get('git_dirty')})",
           f"- Parameters: {report['parameters']}", "",
           "Only black padding is measured. A very dark night photo can be flagged by mistake.", "",
           f"Images measured: {report['images']['measured']}, flagged: {report['images']['letterboxed']}, "
           f"kinds: {report['images']['kinds']}, entirely dark: {report['images']['all_dark']}", "",
           "## Objects in padded images, per class", "",
           "| class | objects | in padded images | share |", "|---|---|---|---|"]
    out += [f"| {c} | {v['objects']} | {v['in_letterboxed_images']} | {v['share']} |"
            for c, v in report["per_class"].items()]
    out += ["", "## By source family (guessed from file names)", "",
            "| family | objects | in padded images | share |", "|---|---|---|---|"]
    out += [f"| {f} | {v['objects']} | {v['in_letterboxed_images']} | {v['share']} |"
            for f, v in report["per_family"].items()]
    out += ["", "## How well does the padding flag alone predict the class? (in-sample, optimistic)", "",
            "| feature | accuracy | balanced accuracy | recall per class |", "|---|---|---|---|"]
    out += [f"| {n} | {b['accuracy']} | {b['balanced_accuracy']} | {b['recall_per_class']} |"
            for n, b in report["shortcut_baselines"].items()]
    out += ["", "## Most padded images (to check by eye with the show tool)", ""]
    out += [f"- {e['image_name']} ({e['image_id']}): pad {e['pad_fraction']}, {e['kind']}"
            for e in report["images"]["most_padded"]]
    out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    lcfg, paths = cfg["letterbox"], cfg["paths"]
    raw_dir = resolve(paths["raw_dir"])
    images_dir = raw_dir / paths["images_subdir"]
    validated = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    if not (validated / "labels_curated.csv").is_file():
        print("ERROR: labels_curated.csv not found. Run src.validation.curate first.")
        return 1

    rows, failed = [], []
    for r in tqdm(load_manifest(raw_dir), desc="Measuring", unit="img"):
        try:
            gray = load_gray_thumb(images_dir / r["saved_filename"], int(lcfg["thumb_max_side"]))
            m = measure_bars(gray, int(lcfg["black_max_value"]), float(lcfg["min_pad_fraction"]))
        except Exception as exc:
            failed.append((r["image_id"], type(exc).__name__))
            continue
        rows.append({"image_id": r["image_id"], "image_name": r["original_name"],
                     **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}})
    if failed:
        print(f"ERROR: could not measure {len(failed)} image(s): {failed[:5]}")
        return 1
    write_csv(validated / "letterbox.csv", rows, COLUMNS)

    flag = {r["image_id"]: bool(r["letterboxed"]) for r in rows}
    families = compile_families(cfg["source_families"])
    objects = _read(validated / "labels_curated.csv")
    per_class = {label: {"objects": 0, "in_letterboxed_images": 0} for label in cfg["class_names"].values()}
    per_family = defaultdict(lambda: {"objects": 0, "in_letterboxed_images": 0})
    items_flag, items_family = [], []
    for o in objects:
        padded = flag.get(o["image_id"], False)
        family = classify_family(o["image_name"], families)
        per_class[o["label"]]["objects"] += 1
        per_class[o["label"]]["in_letterboxed_images"] += padded
        per_family[family]["objects"] += 1
        per_family[family]["in_letterboxed_images"] += padded
        items_flag.append((str(padded), o["label"]))
        items_family.append((f"{family}|{padded}", o["label"]))
    for v in list(per_class.values()) + list(per_family.values()):
        v["share"] = _share(v["in_letterboxed_images"], v["objects"])

    ordered = sorted(rows, key=lambda r: -float(r["pad_fraction"]))
    report = {
        "generated_utc": utc_now(), **git_info(), "parameters": dict(lcfg),
        "images": {"measured": len(rows), "letterboxed": sum(flag.values()),
                   "kinds": dict(Counter(r["kind"] for r in rows if r["letterboxed"])),
                   "all_dark": sum(1 for r in rows if r["all_dark"]),
                   "most_padded": [{"image_id": r["image_id"], "image_name": r["image_name"],
                                    "pad_fraction": r["pad_fraction"], "kind": r["kind"]} for r in ordered[:8]]},
        "per_class": per_class,
        "per_family": dict(sorted(per_family.items(), key=lambda kv: -kv[1]["objects"])),
        "shortcut_baselines": {
            "no information": shortcut_baseline([("all", o["label"]) for o in objects]),
            "padding flag": shortcut_baseline(items_flag),
            "source family + padding flag": shortcut_baseline(items_family)},
    }
    write_text_atomic(reports_dir / "letterbox_report.json", json.dumps(report, indent=2))
    write_text_atomic(reports_dir / "letterbox_report.md", report_markdown(report))

    print("=== Letterbox report ===")
    print(f"Images measured {len(rows)}, flagged {report['images']['letterboxed']}, "
          f"kinds {report['images']['kinds']}, entirely dark {report['images']['all_dark']}")
    for label, v in per_class.items():
        print(f"{label:15s} objects={v['objects']:4d} in padded images={v['in_letterboxed_images']:4d} share={v['share']}")
    print("\nBy source family:")
    for family, v in report["per_family"].items():
        print(f"  {family:16s} objects={v['objects']:4d} padded share={v['share']}")
    print("\nShortcut baselines (in-sample, optimistic):")
    for name, b in report["shortcut_baselines"].items():
        print(f"  {name:30s} acc={b['accuracy']} balanced={b['balanced_accuracy']} recall={b['recall_per_class']}")
    print("\nMost padded images (check with the show tool):")
    for e in report["images"]["most_padded"]:
        print(f"  {e['image_name'][:40]:40s} pad={e['pad_fraction']} {e['kind']}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure black padding per image")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))