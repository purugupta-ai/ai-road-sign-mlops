"""Grouped, class- and source-aware train / val / test split.

Rules (checked by verify_split and by the gates):
  * The unit of the split is a GROUP of look-alike images, never a single image: near-duplicate
    pairs (flip-aware hash distance <= group_max_bits) and frames of one video (same sequence key)
    are merged first, so no scene is shared between train, val and test.
  * Images on the label review list may only go to train.
  * Images excluded by curation get the split "excluded" and are never used.
  * Groups are assigned greedily so that images, objects per class, images per class and the
    source families (guessed from file names) stay close to the target ratios. The positive class
    is weighted more. A fixed seed makes the result reproducible.
  * FROZEN SPLITS: an image that already has a split in data/splits/split_assignments.csv keeps it
    for good (the file is a persisted DVC output, so the previous result is still on disk when the
    stage runs). Only new images are assigned, and a new image that is a look-alike of an old one
    goes to that image's split. This keeps old test results valid when data is added later.
    `--rebuild` ignores the old file and re-splits everything (the old test set is then void).
  * The stage fails (exit code 1) if a rule is broken, a share is too far from its target, or the
    validation or test set holds too few positive-class objects.

Reads : data/validated/images_curated.csv, labels_curated.csv, near_duplicate_pairs.csv,
        label_review_candidates.csv (optional), letterbox.csv (optional), data/raw/manifest.csv
Writes: data/splits/split_assignments.csv, split_summary.json, artifacts/reports/split_report.md

    python -m src.data_splitting.make_split
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.validation.bias_checks import classify_family, compile_families
from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic
from src.validation.near_duplicates import build_groups
from src.validation.raw_integrity import load_manifest
from src.validation.report import write_csv

SPLITS = ("train", "val", "test")
ASSIGN_COLUMNS = ["image_id", "image_name", "split", "group_id", "group_size", "source_family",
                  "n_objects", "classes", "letterboxed", "roboflow_split", "sha256", "note"]


# --------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------
def sequence_key(name: str, pattern: re.Pattern) -> str | None:
    """The shared part of the file name of frames cut from one video, or None."""
    match = pattern.match(name)
    return match.group("key") if match else None


def make_groups(ids: list[str], names: dict[str, str], pairs: list[tuple], max_bits: int,
                seq_pattern: re.Pattern) -> dict[str, str]:
    """image id -> group id. Joins look-alike pairs and frames of one video."""
    id_set = set(ids)
    used = [(a, b, d, v) for a, b, d, v in pairs if a in id_set and b in id_set and d <= max_bits]
    by_key: dict[str, list[str]] = defaultdict(list)
    for image_id in sorted(ids):
        key = sequence_key(names[image_id], seq_pattern)
        if key:
            by_key[key].append(image_id)
    for members in by_key.values():
        used += [(members[0], other, 0, "sequence") for other in members[1:]]
    labels = build_groups(sorted(ids), used, max_bits)
    return {image_id: "s" + group[1:] for image_id, group in labels.items()}


def group_features(members: list[str], info: dict) -> Counter:
    """Counts that the assignment tries to keep balanced."""
    feat: Counter = Counter()
    for image_id in members:
        item = info[image_id]
        family = item["family"]
        feat["images"] += 1
        feat[f"fam_img:{family}"] += 1
        for label, count in item["counts"].items():
            if count > 0:
                feat[f"obj:{label}"] += count
                feat[f"img:{label}"] += 1
                feat[f"fam_obj:{family}:{label}"] += count
    return feat


def dimension_weight(dim: str, positive: str, positive_weight: float, family_weight: float) -> float:
    weight = family_weight if dim.startswith("fam_") else 1.0
    if dim.endswith(":" + positive):
        weight *= positive_weight
    return weight


def assign_groups(features: dict[str, Counter], forced_train: set[str], ratios: dict[str, float],
                  seed: int, positive: str, positive_weight: float, family_weight: float,
                  fixed: dict[str, str] | None = None) -> dict[str, str]:
    """Greedy, chi-square-style balancing. Bigger groups first; ties broken by the seed.

    `fixed` maps group id -> split for groups whose split is already decided (frozen from an earlier
    run). They are placed first, count towards the balance, and are never moved.
    """
    fixed = fixed or {}
    totals: Counter = Counter()
    for feat in features.values():
        totals.update(feat)
    weight = {d: dimension_weight(d, positive, positive_weight, family_weight) for d in totals}
    target = {s: {d: ratios[s] * totals[d] for d in totals} for s in SPLITS}
    current = {s: Counter() for s in SPLITS}
    result: dict[str, str] = {}

    for gid in sorted(fixed):
        if gid in features:
            result[gid] = fixed[gid]
            current[fixed[gid]].update(features[gid])
    for gid in sorted(forced_train):
        if gid not in result:
            result[gid] = "train"
            current["train"].update(features[gid])

    rng = random.Random(seed)
    rest = sorted(g for g in features if g not in result)
    rng.shuffle(rest)
    rest.sort(key=lambda g: (-features[g]["images"], -features[g]["obj:" + positive]))   # stable sort

    for gid in rest:
        feat = features[gid]
        deltas = {}
        for s in SPLITS:
            total = 0.0
            for dim, value in feat.items():
                before = current[s][dim] - target[s][dim]
                after = before + value
                total += weight[dim] * (after * after - before * before) / max(totals[dim], 1)
            deltas[s] = total
        best = min(deltas.values())
        choices = [s for s in SPLITS if deltas[s] <= best + 1e-12]
        chosen = choices[0] if len(choices) == 1 else rng.choice(choices)
        result[gid] = chosen
        current[chosen].update(feat)
    return result


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def verify_split(image_split: dict, image_group: dict, included_ids: set, excluded_ids: set,
                 review_ids: set, pairs: list, max_bits: int, sha256: dict,
                 objects_per_image: dict) -> list[str]:
    """Return a list of problems. Empty means the split is clean."""
    problems: list[str] = []
    for image_id in sorted(included_ids):
        if image_split.get(image_id) not in SPLITS:
            problems.append(f"image {image_id} is not assigned to train/val/test")
        if objects_per_image.get(image_id, 0) == 0:
            problems.append(f"included image {image_id} has no kept object")
    for image_id in sorted(excluded_ids):
        if image_split.get(image_id) != "excluded":
            problems.append(f"excluded image {image_id} is not marked as excluded")

    splits_of_group: dict[str, set] = defaultdict(set)
    for image_id in included_ids:
        splits_of_group[image_group[image_id]].add(image_split.get(image_id))
    for gid, splits in sorted(splits_of_group.items()):
        if len(splits) > 1:
            problems.append(f"group {gid} spans several splits: {sorted(map(str, splits))}")

    for a, b, distance, _ in pairs:
        if distance <= max_bits and a in included_ids and b in included_ids \
                and image_split.get(a) != image_split.get(b):
            problems.append(f"look-alike pair ({a}, {b}, {distance} bits) is split between "
                            f"{image_split.get(a)} and {image_split.get(b)}")

    for image_id in sorted(review_ids & included_ids):
        if image_split.get(image_id) != "train":
            problems.append(f"review-list image {image_id} is in {image_split.get(image_id)}")

    seen: dict[str, str] = {}
    for image_id in sorted(included_ids):
        digest = sha256.get(image_id)
        if not digest:
            continue
        if digest in seen and image_split.get(seen[digest]) != image_split.get(image_id):
            problems.append(f"identical file content in {seen[digest]} and {image_id} is split between "
                            f"{image_split.get(seen[digest])} and {image_split.get(image_id)}")
        seen.setdefault(digest, image_id)
    return problems


def split_metrics(image_split: dict, info: dict, group_of: dict, labels: list[str]) -> dict:
    images = {s: 0 for s in SPLITS}
    objects = {s: {label: 0 for label in labels} for s in SPLITS}
    images_with = {s: {label: 0 for label in labels} for s in SPLITS}
    family_images: dict[str, dict] = defaultdict(lambda: {s: 0 for s in SPLITS})
    family_objects: dict[str, dict] = defaultdict(lambda: {label: {s: 0 for s in SPLITS} for label in labels})
    group_sets = {s: set() for s in SPLITS}
    for image_id, split in image_split.items():
        if split not in SPLITS:
            continue
        item = info[image_id]
        images[split] += 1
        group_sets[split].add(group_of[image_id])
        family_images[item["family"]][split] += 1
        for label in labels:
            count = item["counts"].get(label, 0)
            if count:
                objects[split][label] += count
                images_with[split][label] += 1
                family_objects[item["family"]][label][split] += count
    return {"images": images, "groups": {s: len(group_sets[s]) for s in SPLITS},
            "objects": objects, "images_with": images_with,
            "family_images": dict(sorted(family_images.items())),
            "family_objects": dict(sorted(family_objects.items()))}


def check_gates(metrics: dict, ratios: dict, labels: list[str], positive: str, gates: dict) -> list[str]:
    problems: list[str] = []
    total_images = sum(metrics["images"].values())
    for s in SPLITS:
        share = metrics["images"][s] / total_images if total_images else 0.0
        if abs(share - ratios[s]) > gates["max_image_share_error"]:
            problems.append(f"{s} holds {share:.3f} of the images (target {ratios[s]:.2f})")
    for label in labels:
        total = sum(metrics["objects"][s][label] for s in SPLITS)
        if not total:
            continue
        for s in SPLITS:
            share = metrics["objects"][s][label] / total
            if abs(share - ratios[s]) > gates["max_object_share_error"]:
                problems.append(f"{s} holds {share:.3f} of the {label} objects (target {ratios[s]:.2f})")
    for s in ("val", "test"):
        count = metrics["objects"][s][positive]
        if count < gates["min_positive_objects_val_test"]:
            problems.append(f"{s} has only {count} {positive} objects "
                            f"(minimum {gates['min_positive_objects_val_test']})")
    return problems


def interval_halfwidth(n: int, p: float = 0.8) -> float | None:
    """Approximate 95 percent half-width of a proportion measured on n objects."""
    return 1.96 * math.sqrt(p * (1 - p) / n) if n > 0 else None


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def load_previous_split(path: Path) -> dict[str, str]:
    """image id -> split from an earlier run (only train/val/test rows). Empty when there is none."""
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {r["image_id"]: r["split"] for r in csv.DictReader(fh) if r.get("split") in SPLITS}


def freeze_plan(members: dict[str, list[str]], previous: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Group id -> split for groups that contain an already-assigned image, plus conflict messages.

    A group whose old members sit in different splits is a conflict: the old images keep their split
    (never moved), new members follow the first old member, and the conflict is reported.
    """
    fixed: dict[str, str] = {}
    conflicts: list[str] = []
    for gid, ids in members.items():
        old = sorted((i, previous[i]) for i in ids if i in previous)
        if not old:
            continue
        fixed[gid] = old[0][1]
        if len({s for _, s in old}) > 1:
            conflicts.append(f"group {gid} joins images that were already in different splits: "
                             + ", ".join(f"{i}={s}" for i, s in old[:6]))
    return fixed, conflicts


def report_markdown(summary: dict) -> str:
    m, labels = summary["metrics"], summary["labels"]
    positive, ratios = summary["positive_class"], summary["ratios"]
    total_images = sum(m["images"].values())
    out = ["# Train / validation / test split", "",
           f"- Generated (UTC): {summary['generated_utc']}",
           f"- Code commit: `{summary.get('git_commit')}` (code changed since commit: {summary.get('git_dirty')})",
           f"- Seed {summary['seed']}, grouping threshold {summary['group_max_bits']} bits",
           f"- Split fingerprint: `{summary['split_fingerprint']}`",
           f"- Raw data fingerprint: `{summary.get('dataset_fingerprint')}`",
           f"- **Verdict: {summary['verdict']}**", "",
           "The unit of the split is a group of look-alike images (and frames of one video). Images on the "
           "label review list can only be in train. Excluded images are not used anywhere.", ""]
    frozen = summary.get("frozen")
    if frozen:
        out += [f"Frozen split: {frozen['kept']} images kept their earlier split, {frozen['new']} are new "
                f"(assigned: {frozen['new_by_split']}).", ""]
    elif summary.get("rebuilt"):
        out += ["**The split was rebuilt from scratch (`--rebuild`): earlier test results are void.**", ""]
    out += ["## Images and groups", ""]
    out.append(md_table(["split", "images", "share", "target", "groups"],
                        [[s, m["images"][s], percent(m["images"][s], total_images),
                          f"{100 * ratios[s]:.0f}%", m["groups"][s]] for s in SPLITS]))
    for label in labels:
        total = sum(m["objects"][s][label] for s in SPLITS)
        out += ["", f"## {label}", ""]
        out.append(md_table(["split", "objects", "share of objects", "images containing it"],
                            [[s, m["objects"][s][label], percent(m["objects"][s][label], total),
                              m["images_with"][s][label]] for s in SPLITS]))
    out += ["", f"## How precise can a {positive} measurement be?", "",
            "Approximate 95 percent half-width of a recall or precision value near 0.8, measured on this many objects:", ""]
    rows = []
    for s in ("val", "test"):
        n = m["objects"][s][positive]
        half = interval_halfwidth(n)
        rows.append([s, n, f"+/- {100 * half:.1f} points" if half is not None else "-"])
    out.append(md_table(["split", f"{positive} objects", "uncertainty"], rows))
    out += ["", "## Images per source family (family = guess from file names)", ""]
    out.append(md_table(["family"] + list(SPLITS),
                        [[f] + [v[s] for s in SPLITS] for f, v in m["family_images"].items()]))
    out += ["", f"## {positive} objects per source family", ""]
    out.append(md_table(["family"] + list(SPLITS),
                        [[f, *[v[positive][s] for s in SPLITS]] for f, v in m["family_objects"].items()]))
    out += ["", "## Problems", ""]
    out += [f"- {p}" for p in summary["problems"]] if summary["problems"] else ["None."]
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    scfg, paths = cfg["split"], cfg["paths"]
    validated = resolve(paths["validated_dir"])
    raw_dir = resolve(paths["raw_dir"])
    out_dir = resolve(scfg["out_dir"])
    reports_dir = resolve(paths["reports_dir"])
    for needed in ("images_curated.csv", "labels_curated.csv", "near_duplicate_pairs.csv"):
        if not (validated / needed).is_file():
            print(f"ERROR: {needed} not found. Run src.validation.run_all first.")
            return 1

    ratios = {s: float(scfg["ratios"][s]) for s in SPLITS}
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        print("ERROR: split ratios must add up to 1")
        return 1
    try:
        seq_pattern = re.compile(scfg["sequence_key_regex"])
    except re.error as exc:
        print(f"ERROR: sequence_key_regex is not a valid pattern: {exc}")
        return 1
    if "key" not in seq_pattern.groupindex:
        print("ERROR: sequence_key_regex needs a group named 'key'")
        return 1

    labels = [cfg["class_names"][k] for k in sorted(cfg["class_names"])]
    positive = cfg["positive_class"]
    families = compile_families(cfg["source_families"])

    images = read_rows(validated / "images_curated.csv")
    names = {r["image_id"]: r["image_name"] for r in images}
    included = {r["image_id"] for r in images if r["included"] == "True"}
    excluded = {r["image_id"]: r.get("exclusion_reason", "") for r in images if r["included"] != "True"}
    counts: dict[str, Counter] = defaultdict(Counter)
    for o in read_rows(validated / "labels_curated.csv"):
        counts[o["image_id"]][o["label"]] += 1
    info = {i: {"family": classify_family(names[i], families), "counts": counts.get(i, Counter())}
            for i in included}

    pairs = [(r["image_id_a"], r["image_id_b"], int(r["distance"]), r["matched_variant"])
             for r in read_rows(validated / "near_duplicate_pairs.csv")]
    review_path = validated / "label_review_candidates.csv"
    review = {r["image_id"] for r in read_rows(review_path)} if review_path.is_file() else set()
    letterbox_path = validated / "letterbox.csv"
    letterbox = ({r["image_id"]: r["letterboxed"] for r in read_rows(letterbox_path)}
                 if letterbox_path.is_file() else {})
    manifest = {r["image_id"]: r for r in load_manifest(raw_dir)}
    sha = {i: r.get("sha256", "") for i, r in manifest.items()}
    roboflow = {i: r.get("roboflow_split", "") for i, r in manifest.items()}

    max_bits = int(scfg["group_max_bits"])
    group_of = make_groups(sorted(included), names, pairs, max_bits, seq_pattern)
    members: dict[str, list[str]] = defaultdict(list)
    for image_id, gid in group_of.items():
        members[gid].append(image_id)
    features = {gid: group_features(sorted(m), info) for gid, m in members.items()}
    forced = {group_of[i] for i in review & included}
    previous = {} if args.rebuild else load_previous_split(out_dir / "split_assignments.csv")
    previous = {i: s for i, s in previous.items() if i in included}
    fixed, conflicts = freeze_plan(members, previous)
    group_split = assign_groups(features, forced, ratios, int(scfg["seed"]), positive,
                                float(scfg["positive_weight"]), float(scfg["family_weight"]), fixed)

    image_split = {i: previous.get(i, group_split[group_of[i]]) for i in included}
    image_split.update({i: "excluded" for i in excluded})
    new_ids = included - set(previous)
    frozen_info = ({"kept": len(previous), "new": len(new_ids),
                    "new_by_split": dict(Counter(image_split[i] for i in new_ids))} if previous else None)

    objects_per_image = {i: sum(info[i]["counts"].values()) for i in included}
    problems = verify_split(image_split, group_of, included, set(excluded), review, pairs, max_bits,
                            sha, objects_per_image)
    metrics = split_metrics(image_split, info, group_of, labels)
    problems += conflicts
    problems += check_gates(metrics, ratios, labels, positive, scfg["gates"])

    rows = []
    for image_id in sorted(image_split):
        if image_id in included:
            item, gid = info[image_id], group_of[image_id]
            rows.append({"image_id": image_id, "image_name": names[image_id], "split": image_split[image_id],
                         "group_id": gid, "group_size": len(members[gid]), "source_family": item["family"],
                         "n_objects": sum(item["counts"].values()),
                         "classes": "+".join(sorted(l for l, n in item["counts"].items() if n)),
                         "letterboxed": letterbox.get(image_id, ""), "roboflow_split": roboflow.get(image_id, ""),
                         "sha256": sha.get(image_id, ""),
                         "note": "review list: train only" if image_id in review else ""})
        else:
            rows.append({"image_id": image_id, "image_name": names[image_id], "split": "excluded",
                         "group_id": "", "group_size": "", "source_family": "", "n_objects": 0, "classes": "",
                         "letterboxed": "", "roboflow_split": roboflow.get(image_id, ""),
                         "sha256": sha.get(image_id, ""), "note": "excluded: " + excluded[image_id]})
    write_csv(out_dir / "split_assignments.csv", rows, ASSIGN_COLUMNS)

    fingerprint = hashlib.sha256("\n".join(f"{i}:{image_split[i]}" for i in sorted(image_split))
                                 .encode("utf-8")).hexdigest()
    dataset_fingerprint = None
    try:
        quality = json.loads((reports_dir / "data_quality_report.json").read_text(encoding="utf-8"))
        dataset_fingerprint = quality["raw_integrity"]["dataset_fingerprint"]
    except (OSError, ValueError, KeyError):
        pass

    summary = {"generated_utc": utc_now(), **git_info(), "seed": int(scfg["seed"]), "ratios": ratios,
               "group_max_bits": max_bits, "labels": labels, "positive_class": positive,
               "split_fingerprint": fingerprint, "dataset_fingerprint": dataset_fingerprint,
               "groups_total": len(members), "review_images_forced_to_train": len(review & included),
               "excluded_images": len(excluded), "frozen": frozen_info, "rebuilt": bool(args.rebuild),
               "metrics": metrics, "problems": problems,
               "verdict": "FAIL" if problems else "PASS"}
    write_text_atomic(out_dir / "split_summary.json", json.dumps(summary, indent=2))
    write_text_atomic(reports_dir / "split_report.md", report_markdown(summary))

    print("=== Split summary ===")
    total_images = sum(metrics["images"].values())
    for s in SPLITS:
        parts = ", ".join(f"{label}={metrics['objects'][s][label]}" for label in labels)
        print(f"{s:6s} images={metrics['images'][s]:4d} ({100 * metrics['images'][s] / total_images:4.1f}%)  "
              f"groups={metrics['groups'][s]:4d}  objects: {parts}")
    print(f"Groups: {len(members)}  |  review images forced to train: {len(review & included)}  |  excluded: {len(excluded)}")
    if frozen_info:
        print(f"Frozen: {frozen_info['kept']} images kept their split, {frozen_info['new']} new "
              f"{frozen_info['new_by_split']}")
    print(f"Split fingerprint: {fingerprint}")
    print(f"VERDICT: {summary['verdict']}")
    for problem in problems[:20]:
        print("  PROBLEM:", problem)
    print(f"Report: {reports_dir / 'split_report.md'}")
    return 1 if problems else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create the grouped train/val/test split")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--rebuild", action="store_true",
                   help="ignore the earlier split and assign every image again (voids old test results)")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))