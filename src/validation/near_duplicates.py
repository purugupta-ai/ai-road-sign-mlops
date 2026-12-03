"""Near-duplicate image detection with a flip-aware perceptual hash.

Why: video frames and augmented copies of ONE scene must never land in different
train / validation / test splits. This stage finds such look-alikes and builds groups
that the splitter (Phase 4) keeps together.

Method ("difference hash", dHash): each image is made upright (EXIF), turned to grey,
shrunk to (side+1) x side pixels, and every pixel is compared with its right neighbour.
That gives side*side bits. Two images are look-alikes when few bits differ (Hamming
distance). Hashes of the flipped versions are also compared, so flipped copies match.

Limits: it finds copies of the same scene (frames, flips, brightness or compression
changes, small shifts). It does NOT reliably find the same sign photographed from a
different position or crops at a very different scale.

The grouping threshold in the config is PROVISIONAL: the report prints how the results
change across thresholds so the final choice can be made from evidence.

    python -m src.validation.near_duplicates
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.raw_integrity import load_manifest

VARIANTS = ("identity", "hflip", "vflip", "rot180")
_TRANSPOSE = {
    "identity": None,
    "hflip": Image.Transpose.FLIP_LEFT_RIGHT,
    "vflip": Image.Transpose.FLIP_TOP_BOTTOM,
    "rot180": Image.Transpose.ROTATE_180,
}
NN_BIN_EDGES = [4, 8, 16, 24, 32, 48, 64, 96]


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------
def _to_gray(im: Image.Image) -> Image.Image:
    """Grey image; transparent pixels are placed on white so they are not random."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(background, rgba)
    return im.convert("L")


def thumbnail_gray(path: Path, side: int) -> Image.Image:
    """Upright (EXIF applied), grey, (side+1) x side thumbnail."""
    with Image.open(path) as im:
        try:
            im.draft("RGB", (side * 16, side * 16))   # fast decode of big JPEGs; ignored otherwise
        except Exception:
            pass
        upright = ImageOps.exif_transpose(im)
        gray = _to_gray(upright)
        return gray.resize((side + 1, side), Image.Resampling.LANCZOS)


def dhash_int(thumb: Image.Image, side: int) -> int:
    data = thumb.tobytes()
    width = side + 1
    value = 0
    for y in range(side):
        base = y * width
        for x in range(side):
            value = (value << 1) | (1 if data[base + x] > data[base + x + 1] else 0)
    return value


def hash_variants(thumb: Image.Image, side: int) -> dict[str, int]:
    result = {}
    for variant in VARIANTS:
        transform = _TRANSPOSE[variant]
        image = thumb if transform is None else thumb.transpose(transform)
        result[variant] = dhash_int(image, side)
    return result


def hash_image_file(path: Path, side: int) -> dict[str, int]:
    return hash_variants(thumbnail_gray(path, side), side)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def best_distance(base: int, variants: dict[str, int]) -> tuple[int, str]:
    """Smallest distance between 'base' and any variant (flip) of the other image."""
    best, best_variant = 10**9, "identity"
    for variant in VARIANTS:
        d = hamming(base, variants[variant])
        if d < best:
            best, best_variant = d, variant
    return best, best_variant


# --------------------------------------------------------------------------
# Pairs and groups
# --------------------------------------------------------------------------
def find_pairs(ids: list[str], hashes: dict[str, dict[str, int]], max_bits: int):
    """All pairs within max_bits, plus every image's nearest-neighbour distance."""
    pairs = []
    nearest = {i: (10**9, "") for i in ids}
    for index, a in enumerate(ids):
        base = hashes[a]["identity"]
        for b in ids[index + 1:]:
            distance, variant = best_distance(base, hashes[b])
            if distance < nearest[a][0]:
                nearest[a] = (distance, b)
            if distance < nearest[b][0]:
                nearest[b] = (distance, a)
            if distance <= max_bits:
                pairs.append((a, b, distance, variant))
    pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    return pairs, nearest


def build_groups(ids: list[str], pairs, threshold: int) -> dict[str, str]:
    """Union-find: images joined by pairs within the threshold share a group id."""
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, distance, _ in pairs:
        if distance <= threshold:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    labels, result = {}, {}
    for image_id in sorted(ids):
        root = find(image_id)
        if root not in labels:
            labels[root] = f"g{len(labels) + 1:04d}"
        result[image_id] = labels[root]
    return result


def sensitivity(ids, pairs, thresholds, rf_split, class_sets) -> list[dict]:
    rows = []
    for t in thresholds:
        close = [p for p in pairs if p[2] <= t]
        sizes = Counter(build_groups(ids, close, t).values())
        crossing = sum(1 for a, b, _, _ in close if rf_split.get(a) != rf_split.get(b))
        disjoint = sum(1 for a, b, _, _ in close
                       if class_sets.get(a) and class_sets.get(b) and not (class_sets[a] & class_sets[b]))
        rows.append({
            "max_bits": t, "pairs": len(close),
            "images_in_groups_of_2_or_more": sum(s for s in sizes.values() if s > 1),
            "groups": len(sizes), "largest_group": max(sizes.values()),
            "pairs_crossing_roboflow_splits": crossing,
            "pairs_with_no_class_in_common": disjoint,
        })
    return rows


# --------------------------------------------------------------------------
# Hash cache (so re-runs are fast and changed files are re-hashed)
# --------------------------------------------------------------------------
def load_cache(path: Path, side: int) -> dict:
    cache = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    if int(row["hash_side"]) == side:
                        cache[row["image_id"]] = (row["sha256"], {v: int(row[v], 16) for v in VARIANTS})
                except (KeyError, ValueError):
                    continue
    return cache


def save_cache(path: Path, side: int, shas: dict, hashes: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "sha256", "hash_side", *VARIANTS])
        writer.writeheader()
        for image_id in sorted(hashes):
            writer.writerow({"image_id": image_id, "sha256": shas[image_id], "hash_side": side,
                             **{v: format(hashes[image_id][v], "x") for v in VARIANTS}})
    tmp.replace(path)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    nd, paths = cfg["near_duplicates"], cfg["paths"]
    raw_dir = resolve(paths["raw_dir"])
    images_dir = raw_dir / paths["images_subdir"]
    validated_dir = resolve(paths["validated_dir"])
    reports_dir = resolve(paths["reports_dir"])
    side = int(nd["hash_side"])
    provisional = int(nd["max_bits_provisional"])
    candidate_max = int(nd["candidate_max_bits"])
    thresholds = sorted(t for t in nd["report_thresholds"] if t <= candidate_max)

    objects_csv = validated_dir / "objects.csv"
    if not objects_csv.is_file():
        print("ERROR: data/validated/objects.csv not found. Run src.validation.run_validation first.")
        return 1

    rows = load_manifest(raw_dir)
    ids = sorted(r["image_id"] for r in rows)
    names = {r["image_id"]: r["original_name"] for r in rows}
    rf_split = {r["image_id"]: r.get("roboflow_split", "") for r in rows}
    shas = {r["image_id"]: r.get("sha256", "") for r in rows}
    class_sets: dict[str, set] = {}
    with open(objects_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            class_sets.setdefault(r["image_id"], set()).add(r["label"])

    cache_path = resolve(nd["cache_file"])
    cache = load_cache(cache_path, side)
    hashes, computed, failed = {}, 0, []
    for row in tqdm(rows, desc="Hashing", unit="img"):
        image_id = row["image_id"]
        hit = cache.get(image_id)
        if hit and hit[0] == shas[image_id]:
            hashes[image_id] = hit[1]
            continue
        try:
            hashes[image_id] = hash_image_file(images_dir / row["saved_filename"], side)
            computed += 1
        except Exception as exc:
            failed.append((image_id, type(exc).__name__))
    if failed:
        print(f"ERROR: could not hash {len(failed)} image(s): {failed[:5]}")
        return 1
    save_cache(cache_path, side, shas, hashes)

    pairs, nearest = find_pairs(ids, hashes, candidate_max)
    table = sensitivity(ids, pairs, thresholds, rf_split, class_sets)
    groups = build_groups(ids, pairs, provisional)
    group_sizes = Counter(groups.values())

    nn_hist = Counter()
    for distance, _ in nearest.values():
        label = next((f"<={e}" for e in NN_BIN_EDGES if distance <= e), f">{NN_BIN_EDGES[-1]}")
        nn_hist[label] += 1
    ordered_bins = [f"<={e}" for e in NN_BIN_EDGES] + [f">{NN_BIN_EDGES[-1]}"]

    def classes_text(image_id: str) -> str:
        return "+".join(sorted(class_sets.get(image_id, [])))

    pair_rows = [{"image_id_a": a, "name_a": names[a], "image_id_b": b, "name_b": names[b],
                  "distance": d, "matched_variant": v,
                  "roboflow_split_a": rf_split[a], "roboflow_split_b": rf_split[b],
                  "classes_a": classes_text(a), "classes_b": classes_text(b)}
                 for a, b, d, v in pairs[: int(nd["max_pairs_saved"])]]
    _write_csv(validated_dir / "near_duplicate_pairs.csv", pair_rows,
               ["image_id_a", "name_a", "image_id_b", "name_b", "distance", "matched_variant",
                "roboflow_split_a", "roboflow_split_b", "classes_a", "classes_b"])
    group_rows = [{"image_id": i, "image_name": names[i], "group_id": groups[i],
                   "group_size": group_sizes[groups[i]], "roboflow_split": rf_split[i],
                   "classes": classes_text(i), "nearest_distance": nearest[i][0]} for i in ids]
    _write_csv(validated_dir / "image_groups.csv", group_rows,
               ["image_id", "image_name", "group_id", "group_size", "roboflow_split", "classes",
                "nearest_distance"])

    report = {
        "generated_utc": utc_now(), **git_info(),
        "parameters": {"hash_bits": side * side, "provisional_max_bits": provisional,
                       "candidate_max_bits": candidate_max, "variants": list(VARIANTS)},
        "images_hashed": len(ids), "hashed_this_run": computed,
        "nearest_neighbour_histogram": {b: nn_hist.get(b, 0) for b in ordered_bins},
        "sensitivity": table,
        "provisional_groups": {"threshold": provisional, "groups": len(group_sizes),
                               "singletons": sum(1 for s in group_sizes.values() if s == 1),
                               "largest": max(group_sizes.values()),
                               "size_distribution": {str(k): v for k, v in sorted(Counter(group_sizes.values()).items())}},
        "closest_pairs": pair_rows[:20],
        "limits": ["Finds copies of the same scene; does not reliably find the same sign photographed "
                   "from a different position or at a very different scale.",
                   "The grouping threshold is provisional and must be confirmed by looking at image pairs."],
    }
    write_text_atomic(reports_dir / "near_duplicate_report.json", json.dumps(report, indent=2))

    print(f"\nImages hashed: {len(ids)} (computed this run: {computed})")
    print("\n=== Distance of each image to its NEAREST other image (256-bit hash) ===")
    for b in ordered_bins:
        print(f"  {b:>7s}: {nn_hist.get(b, 0)}")
    print("\n=== Sensitivity to the threshold ===")
    print(f"{'bits':>5s}{'pairs':>7s}{'imgs in groups':>16s}{'groups':>8s}{'largest':>9s}{'cross RF split':>16s}{'no common class':>17s}")
    for r in table:
        print(f"{r['max_bits']:5d}{r['pairs']:7d}{r['images_in_groups_of_2_or_more']:16d}{r['groups']:8d}"
              f"{r['largest_group']:9d}{r['pairs_crossing_roboflow_splits']:16d}{r['pairs_with_no_class_in_common']:17d}")
    print(f"\nProvisional groups at {provisional} bits: {report['provisional_groups']}")
    print("\nClosest pairs (distance, variant, names, classes):")
    for p in pair_rows[:10]:
        print(f"  {p['distance']:3d} {p['matched_variant']:8s} {p['name_a'][:28]:28s} | {p['name_b'][:28]:28s} | {p['classes_a']} / {p['classes_b']}")
    print(f"\nFiles: data/validated/image_groups.csv, near_duplicate_pairs.csv; {reports_dir / 'near_duplicate_report.json'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Find near-duplicate images")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))