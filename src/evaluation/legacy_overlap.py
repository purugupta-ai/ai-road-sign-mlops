"""Which of our validation and test images did the old (legacy) models probably see during training?

The legacy models were trained on the same Roboflow project with a different split, so some of our validation and
test images may have been in their training data. That would flatter them. This stage compares our images with the
legacy training images by three signals, from strongest to weakest:

  exact   same file checksum (sha256)
  name    same original file name (Roboflow adds ".rf.<code>" to exported names; that part is ignored)
  look    near-identical picture: flip-aware perceptual hash within the same bit distance used for our own split

An image of ours that matches on any signal counts as "seen". The rest are "clean" for the legacy models. The clean
list can be used to re-score the legacy models on images they cannot have trained on:

    python -m src.evaluation.legacy_overlap --legacy-images "E:\\...\\legacy_dataset"
    python -m src.orchestration.pipeline_run --stages compare --allow-test --only-ids artifacts/reports/legacy_clean_ids.json ...

Writes artifacts/reports/legacy_overlap.json and .md and artifacts/reports/legacy_clean_ids.json.
Folders named "test" inside the legacy data are ignored (the legacy models never trained on them) unless --seen-folders says otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPORT_TAIL = re.compile(r"[._]rf[._][0-9a-f]{16,}$", re.IGNORECASE)
FORMAT_TAIL = re.compile(r"[_.](jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)


def base_name(file_name: str) -> str:
    """'IMG_0012_jpg.rf.ab12...ef.jpg' and 'img_0012.jpg' both become 'img_0012'."""
    stem = Path(file_name).stem.lower()
    stem = EXPORT_TAIL.sub("", stem)
    return FORMAT_TAIL.sub("", stem)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def list_images(roots: list[Path], seen_folders: set[str] | None, ignore_folders: set[str]) -> list[Path]:
    found = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
                continue
            parts = {p.lower() for p in path.relative_to(root).parts[:-1]}
            if parts & ignore_folders:
                continue
            if seen_folders and not (parts & seen_folders):
                continue
            found.append(path)
    return found


def match_images(ours: dict[str, dict], legacy: list[Path], side: int, max_bits: int, log=print) -> dict[str, dict]:
    """ours: image_id -> {"path", "sha256", "name"}. Returns image_id -> {"exact": bool, "name": bool, "look": best distance or None}."""
    from src.validation.near_duplicates import best_distance, hash_image_file
    legacy_sha: dict[str, Path] = {}
    legacy_names: dict[str, Path] = {}
    legacy_hash: list[tuple[int, Path]] = []
    for number, path in enumerate(legacy, start=1):
        if number == 1 or number % 200 == 0 or number == len(legacy):
            log(f"  legacy images read: {number}/{len(legacy)}")
        legacy_sha.setdefault(file_sha256(path), path)
        legacy_names.setdefault(base_name(path.name), path)
        try:
            legacy_hash.append((hash_image_file(path, side)["identity"], path))
        except Exception as error:                                           # noqa: BLE001 - an unreadable image is skipped, not fatal
            log(f"  skipped {path.name}: {error}")
    result = {}
    for image_id, item in ours.items():
        variants = hash_image_file(Path(item["path"]), side)
        best = min((best_distance(base, variants)[0] for base, _ in legacy_hash), default=None)
        result[image_id] = {"exact": bool(item.get("sha256")) and item["sha256"] in legacy_sha,
                            "name": base_name(item["name"]) in legacy_names,
                            "look": best if best is not None and best <= max_bits else None,
                            "closest_bits": best}
    return result


def seen(match: dict) -> bool:
    return bool(match["exact"] or match["name"] or match["look"] is not None)


def summarise(matches: dict[str, dict], split_of: dict[str, str]) -> dict:
    out = {}
    for split in sorted(set(split_of.values())):
        ids = [i for i in matches if split_of[i] == split]
        out[split] = {"images": len(ids), "seen": sum(seen(matches[i]) for i in ids),
                      "exact": sum(matches[i]["exact"] for i in ids), "name": sum(matches[i]["name"] for i in ids),
                      "look": sum(matches[i]["look"] is not None for i in ids)}
        out[split]["clean"] = out[split]["images"] - out[split]["seen"]
    return out


def markdown(report: dict) -> str:
    lines = ["# Legacy training-data overlap", "", f"- Generated (UTC): {report['generated_utc']}",
             f"- Legacy images compared: {report['legacy_images']} (from {', '.join(report['legacy_roots'])})",
             f"- Look-alike rule: perceptual hash within {report['max_bits']} bits (same as our own split)", "",
             "| split | our images | seen by legacy | clean | exact file | same name | look-alike |", "|---|---|---|---|---|---|---|"]
    for split, s in report["summary"].items():
        lines.append(f"| {split} | {s['images']} | {s['seen']} | {s['clean']} | {s['exact']} | {s['name']} | {s['look']} |")
    lines += ["", "'Seen' means at least one signal matched, so it is a lower bound on the true overlap (a legacy picture that was resized, "
              "cropped or re-photographed may not match). 'Clean' images can still have been seen if a signal was missed.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    nd, paths = cfg["near_duplicates"], cfg["paths"]
    side = int(nd["hash_side"])
    max_bits = int(args.max_bits if args.max_bits is not None else cfg.get("split", {}).get("group_max_bits", nd["max_bits_provisional"]))
    roots = [Path(p) for p in args.legacy_images]
    missing = [str(r) for r in roots if not r.is_dir()]
    if missing:
        print(f"ERROR: folder not found: {missing}")
        return 1
    legacy = list_images(roots, set(map(str.lower, args.seen_folders)) or None, set(map(str.lower, args.ignore_folders)))
    if not legacy:
        print("ERROR: no images found in the legacy folder(s) (check the path and the --seen-folders / --ignore-folders settings)")
        return 1
    raw_dir = resolve(paths["raw_dir"])
    manifest = {r["image_id"]: r for r in csv.DictReader(open(raw_dir / "manifest.csv", newline="", encoding="utf-8"))}
    split_of, ours = {}, {}
    with open(resolve("data/splits/split_assignments.csv"), newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["split"] in ("val", "test") and row["image_id"] in manifest:
                m = manifest[row["image_id"]]
                split_of[row["image_id"]] = row["split"]
                ours[row["image_id"]] = {"path": raw_dir / paths["images_subdir"] / m["saved_filename"],
                                         "sha256": m.get("sha256", ""), "name": m.get("original_name") or m["saved_filename"]}
    print(f"{len(ours)} validation/test images against {len(legacy)} legacy images")
    matches = match_images(ours, legacy, side, max_bits)
    summary = summarise(matches, split_of)
    clean = {s: sorted(i for i in matches if split_of[i] == s and not seen(matches[i])) for s in summary}
    report = {"generated_utc": utc_now(), **git_info(), "legacy_roots": [str(r) for r in roots], "legacy_images": len(legacy),
              "max_bits": max_bits, "summary": summary, "per_image": matches}
    out = resolve("artifacts/reports")
    write_text_atomic(out / "legacy_overlap.json", json.dumps(report, indent=2))
    write_text_atomic(out / "legacy_overlap.md", markdown(report))
    write_text_atomic(out / "legacy_clean_ids.json", json.dumps(clean, indent=2))
    for split, s in summary.items():
        print(f"{split}: {s['seen']} of {s['images']} images were probably seen by the legacy models; {s['clean']} are clean")
    print(f"Report: {out / 'legacy_overlap.md'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Find our validation/test images that the legacy models may have trained on")
    p.add_argument("--legacy-images", nargs="+", required=True, help="folder(s) with the legacy training images (searched recursively)")
    p.add_argument("--seen-folders", nargs="*", default=[], help="only use sub-folders with these names (default: all except --ignore-folders)")
    p.add_argument("--ignore-folders", nargs="*", default=["test"], help="sub-folder names to leave out (default: test)")
    p.add_argument("--max-bits", type=int, help="look-alike distance (default: the one used for our split)")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
