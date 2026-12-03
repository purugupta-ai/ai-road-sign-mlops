"""Roboflow ingestion stage.

Downloads the ORIGINAL images and RAW annotation JSON of the existing Roboflow
project into data/raw (or the folder given by --raw-dir).

What this script does NOT do:
  * It never downloads a generated Roboflow dataset version.
  * It never uses Roboflow preprocessing, resizing or augmentation.
  * It never modifies, re-encodes or overwrites a downloaded file.

Run from the project root:
    python -m src.ingestion.roboflow_ingest --list-only
    python -m src.ingestion.roboflow_ingest --raw-dir data/_ingest_test --limit 3 --ids ID1,ID2
    python -m src.ingestion.roboflow_ingest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import PIL
import requests
import yaml
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm

from src.ingestion.roboflow_client import RoboflowClient, RoboflowError

log = logging.getLogger("ingestion")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Columns of manifest.csv (fixed order so the file is stable between runs)
MANIFEST_COLUMNS = [
    "image_id", "original_name", "saved_filename", "annotation_file",
    "status", "error", "warnings",
    "roboflow_split", "created_ms", "tags",
    "bytes", "sha256", "detected_format", "extension_mismatch", "mode",
    "exif_orientation", "file_width", "file_height", "api_width", "api_height",
    "dims_match", "dims_match_if_swapped",
    "search_object_count", "json_object_count", "count_match",
    "object_types", "label_counts", "downloaded_now",
]

# Characters Windows does not allow in file names, and reserved device names
_ILLEGAL_CHARS = '<>:"/\\|?*'
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}

_FORMAT_TO_EXT = {
    "JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "BMP": ".bmp",
    "WEBP": ".webp", "GIF": ".gif", "TIFF": ".tif",
}


# --------------------------------------------------------------------------
# Pure helper functions (no network, no disk) - these are unit tested
# --------------------------------------------------------------------------
def safe_filename(name: str) -> str:
    """Make a file name safe for Windows while changing as little as possible."""
    cleaned = "".join("_" if (c in _ILLEGAL_CHARS or ord(c) < 32) else c for c in name)
    cleaned = cleaned.rstrip(" .")
    if not cleaned:
        return "unnamed"
    if cleaned.split(".")[0].upper() in _RESERVED:
        cleaned = "_" + cleaned
    return cleaned


def plan_filenames(records: list[dict]) -> dict[str, str]:
    """Map image id -> file name to save as.

    Original names are kept. If two images would collide (Windows ignores
    upper/lower case), BOTH get the Roboflow id added, so the result does not
    depend on the order of processing.
    """
    safe = {r["id"]: safe_filename(r["name"]) for r in records}
    counts = Counter(v.lower() for v in safe.values())
    plan: dict[str, str] = {}
    for image_id, fname in safe.items():
        if counts[fname.lower()] > 1:
            stem, ext = os.path.splitext(fname)
            fname = f"{stem}__{image_id}{ext}"
        plan[image_id] = fname
    return plan


def _normalise_ext(ext: str) -> str:
    ext = ext.lower()
    if ext in (".jpg", ".jpeg", ".jfif"):
        return ".jpg"
    if ext in (".tif", ".tiff"):
        return ".tif"
    return ext


def extension_mismatch(name: str, detected_format: str | None) -> bool:
    """True if the file extension disagrees with the real image format."""
    expected = _FORMAT_TO_EXT.get(detected_format or "")
    if expected is None:
        return False
    return _normalise_ext(os.path.splitext(name)[1]) != expected


def summarise_annotation(image_details: dict) -> dict:
    """Summarise the RAW annotation without changing or interpreting it."""
    ann = image_details.get("annotation") or {}
    boxes = ann.get("boxes") or []
    types = Counter(b.get("type", "unknown") for b in boxes)
    labels = Counter(b.get("label", "unknown") for b in boxes)
    return {
        "has_annotation": bool(ann),
        "api_width": ann.get("width"),
        "api_height": ann.get("height"),
        "n_objects": len(boxes),
        "object_types": dict(sorted(types.items())),
        "label_counts": dict(sorted(labels.items())),
    }


# --------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve(path_text: str) -> Path:
    """Relative paths are relative to the project root."""
    p = Path(path_text)
    return p if p.is_absolute() else PROJECT_ROOT / p


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write to a temp file, then rename, so we never leave a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def inspect_image(path: Path) -> dict:
    """Open the REAL file and report what it really is (nothing is modified)."""
    info = {
        "readable": False, "format": None, "width": None, "height": None,
        "mode": None, "exif_orientation": None,
        "bytes": path.stat().st_size, "sha256": None, "error": "",
    }
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    info["sha256"] = digest.hexdigest()
    try:
        with Image.open(path) as im:      # first pass: structural check
            im.verify()
        with Image.open(path) as im:      # second pass: read details and decode fully
            info.update(format=im.format, width=im.width, height=im.height, mode=im.mode)
            try:
                info["exif_orientation"] = im.getexif().get(274)   # 274 = Orientation tag
            except Exception:
                pass
            im.load()
        info["readable"] = True
    except Exception as exc:
        info["error"] = type(exc).__name__
    return info


def git_info() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return {"git_commit": commit or None, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def setup_logging(log_file: Path) -> None:
    """Full detail goes to the log file; only warnings show on the console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[file_handler, console],
        force=True,
    )


# --------------------------------------------------------------------------
# Main pipeline pieces
# --------------------------------------------------------------------------
def save_search_index(raw_dir: Path, total: int, records: list[dict], stamp: str):
    """Keep the raw list of images. Never overwrite it if the dataset changed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "search_index.json"
    new_ids = sorted(r["id"] for r in records)
    changed = False
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        old_ids = sorted(r["id"] for r in old.get("results", []))
        if old_ids == new_ids:
            return target, False
        changed = True
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = raw_dir / f"search_index_{suffix}.json"
        log.warning("The Roboflow dataset differs from the saved index; saved a new index file")
    payload = {"retrieved_utc": stamp, "total": total, "results": records}
    write_bytes_atomic(target, json.dumps(payload, indent=2).encode("utf-8"))
    return target, changed


def process_one(client, record, saved_name, images_dir, ann_dir, delay) -> dict:
    """Fetch (if missing) and verify one image + its raw annotation. Returns a manifest row."""
    image_id = record["id"]
    json_path = ann_dir / f"{image_id}.json"
    img_path = images_dir / saved_name
    row = {
        "image_id": image_id,
        "original_name": record.get("name"),
        "saved_filename": saved_name,
        "annotation_file": json_path.name,
        "status": "failed",
        "error": "",
        "warnings": "",
        "downloaded_now": False,
    }
    warnings: list[str] = []
    try:
        # 1) Raw annotation JSON: saved exactly as Roboflow returned it
        if not json_path.exists():
            write_bytes_atomic(json_path, client.get_image_details(image_id))
            row["downloaded_now"] = True
            time.sleep(delay)
        details = json.loads(json_path.read_text(encoding="utf-8"))
        image = details["image"]

        # 2) Original image bytes: saved exactly as served
        if not img_path.exists():
            client.download_file(image["urls"]["original"], img_path)
            row["downloaded_now"] = True
            time.sleep(delay)

        # 3) Verify what is really on disk
        info = inspect_image(img_path)
        ann = summarise_annotation(image)
        row.update({
            "roboflow_split": record.get("split"),
            "created_ms": record.get("created"),
            "tags": json.dumps(record.get("tags") or []),
            "bytes": info["bytes"],
            "sha256": info["sha256"],
            "detected_format": info["format"],
            "mode": info["mode"],
            "exif_orientation": info["exif_orientation"],
            "file_width": info["width"],
            "file_height": info["height"],
            "api_width": ann["api_width"],
            "api_height": ann["api_height"],
            "search_object_count": (record.get("annotations") or {}).get("count"),
            "json_object_count": ann["n_objects"],
            "object_types": json.dumps(ann["object_types"]),
            "label_counts": json.dumps(ann["label_counts"]),
        })

        if not info["readable"]:
            row["status"] = "unreadable_image"
            row["error"] = info["error"]
            row["warnings"] = "unreadable_image"
            return row

        row["status"] = "ok"
        row["extension_mismatch"] = extension_mismatch(row["original_name"] or "", info["format"])
        if row["extension_mismatch"]:
            warnings.append("extension_mismatch")

        if not ann["has_annotation"]:
            warnings.append("no_annotation")
        try:
            api_w, api_h = int(ann["api_width"]), int(ann["api_height"])
            row["dims_match"] = (info["width"], info["height"]) == (api_w, api_h)
            row["dims_match_if_swapped"] = (info["height"], info["width"]) == (api_w, api_h)
            if not row["dims_match"]:
                warnings.append("dims_mismatch")
        except (TypeError, ValueError):
            warnings.append("api_dims_missing")
        if row["search_object_count"] is not None:
            row["count_match"] = row["search_object_count"] == ann["n_objects"]
            if not row["count_match"]:
                warnings.append("object_count_mismatch")
        if info["exif_orientation"] not in (None, 1):
            warnings.append("exif_rotated")
        row["warnings"] = ";".join(warnings)
    except (RoboflowError, KeyError, OSError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["warnings"] = "failed"
        log.error("Image %s failed: %s", image_id, row["error"])
    return row


def run(args: argparse.Namespace) -> int:
    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    rf_cfg, paths = config["roboflow"], config["paths"]
    raw_dir = resolve(args.raw_dir or paths["raw_dir"])
    images_dir = raw_dir / paths["images_subdir"]
    ann_dir = raw_dir / paths["annotations_subdir"]
    setup_logging(resolve(paths["log_file"]))

    # Secrets and project names come from .env only
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    workspace = os.getenv("ROBOFLOW_WORKSPACE", "").strip()
    project = os.getenv("ROBOFLOW_PROJECT", "").strip()
    if not (api_key and workspace and project) or api_key.startswith("replace_with"):
        print("ERROR: .env is incomplete. Run scripts/check_env.py first.")
        return 1

    client = RoboflowClient(
        api_base=rf_cfg["api_base"], workspace=workspace, project=project, api_key=api_key,
        timeout=rf_cfg["timeout_seconds"], max_retries=rf_cfg["max_retries"],
        backoff=rf_cfg["backoff_seconds"], delay=rf_cfg["request_delay_seconds"],
    )
    started = utc_now()
    t0 = time.time()
    log.info("Ingestion started (project %s/%s)", workspace, project)

    # Step 1: list all images in the project dataset
    try:
        total, records = client.search_all(rf_cfg["search_page_size"])
    except RoboflowError as exc:
        print(f"ERROR while listing images: {exc}")
        return 1
    by_id = {r["id"]: r for r in records}
    duplicates = len(records) - len(by_id)
    all_records = [by_id[i] for i in sorted(by_id)]
    list_complete = (len(all_records) == total) and duplicates == 0

    images_with = Counter()
    objects_in = Counter()
    for r in all_records:
        for cls, n in ((r.get("annotations") or {}).get("classes") or {}).items():
            images_with[cls] += 1
            objects_in[cls] += n
    print(f"Roboflow reports {total} images; received {len(all_records)} unique records.")
    print("Images containing each class:", dict(images_with))
    print("Objects per class (search counts):", dict(objects_in))
    if not list_complete:
        print("WARNING: listed records do not match the reported total.")

    if args.list_only:
        return 0 if list_complete else 1

    # Step 2: choose which images to process
    selected = all_records
    if args.limit or args.ids:
        wanted = {i.strip() for i in (args.ids or "").split(",") if i.strip()}
        unknown = wanted - set(by_id)
        if unknown:
            print(f"ERROR: unknown image id(s): {sorted(unknown)}")
            return 1
        first_n = {r["id"] for r in all_records[: args.limit]} if args.limit else set()
        chosen = wanted | first_n
        selected = [r for r in all_records if r["id"] in chosen]
    partial = len(selected) != len(all_records)

    stamp = utc_now()
    index_path, dataset_changed = save_search_index(raw_dir, total, all_records, stamp)
    plan = plan_filenames(all_records)   # planned on ALL records so names are stable
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Step 3: download / verify each image
    rows = []
    for record in tqdm(selected, desc="Ingesting", unit="img"):
        rows.append(process_one(client, record, plan[record["id"]], images_dir, ann_dir,
                                rf_cfg["request_delay_seconds"]))

    # Step 4: manifest
    manifest_path = raw_dir / ("manifest_partial.csv" if partial else "manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Step 5: summary and source metadata
    ok_rows = [r for r in rows if r["status"] == "ok"]
    bad_rows = [r for r in rows if r["status"] != "ok"]
    class_images, class_objects = Counter(), Counter()
    for r in ok_rows:
        labels = json.loads(r["label_counts"])
        for cls, n in labels.items():
            class_images[cls] += 1
            class_objects[cls] += n
    warning_counts = Counter(w for r in rows for w in r["warnings"].split(";") if w)
    expected = set(config.get("expected_classes", []))
    unexpected_labels = sorted(set(class_objects) - expected)

    finished = utc_now()
    metadata = {
        "source": {"platform": "Roboflow", "workspace": workspace, "project": project,
                   "api_base": rf_cfg["api_base"]},
        "retrieval_method": (
            "Project search (POST /{workspace}/{project}/search, in_dataset=true) to list images; "
            "Image Details (GET /{workspace}/{project}/images/{id}) for the raw annotation JSON; "
            "original image bytes from each image's 'original' URL."),
        "generated_dataset_version_used": False,
        "roboflow_preprocessing_or_augmentation_used": False,
        "run": {"mode": "partial" if partial else "full", "started_utc": started,
                "finished_utc": finished, "duration_seconds": round(time.time() - t0, 1),
                "limit": args.limit, "ids": args.ids},
        "counts": {
            "roboflow_reported_total": total, "records_listed": len(all_records),
            "duplicate_records": duplicates, "selected": len(selected),
            "ok": len(ok_rows), "problems": len(bad_rows),
            "newly_downloaded": sum(1 for r in rows if r["downloaded_now"]),
            "images_per_class": dict(class_images), "objects_per_class": dict(class_objects),
            "warnings": dict(warning_counts), "unexpected_labels": unexpected_labels,
        },
        "dataset_changed_since_saved_index": dataset_changed,
        "files": {"search_index": index_path.name, "manifest": manifest_path.name},
        "environment": {"python": sys.version.split()[0], "requests": requests.__version__,
                        "pillow": PIL.__version__, **git_info()},
    }
    meta_name = "source_metadata_partial.json" if partial else "source_metadata.json"
    write_bytes_atomic(raw_dir / meta_name, json.dumps(metadata, indent=2).encode("utf-8"))

    print("\n=== Ingestion summary ===")
    print(f"Mode               : {'PARTIAL (test)' if partial else 'FULL'}")
    print(f"Processed          : {len(selected)}   OK: {len(ok_rows)}   Problems: {len(bad_rows)}")
    print(f"Newly downloaded   : {metadata['counts']['newly_downloaded']}")
    print(f"Warnings           : {dict(warning_counts) or 'none'}")
    print(f"Unexpected labels  : {unexpected_labels or 'none'}")
    print(f"Manifest           : {manifest_path}")
    log.info("Ingestion finished: %d ok, %d problems", len(ok_rows), len(bad_rows))
    return 0 if (not bad_rows and list_complete) else 1


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest original Roboflow project data into data/raw")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--raw-dir", default=None, help="override the output folder (for tests)")
    p.add_argument("--limit", type=int, default=None, help="process only the first N images")
    p.add_argument("--ids", default=None, help="comma-separated image ids to include")
    p.add_argument("--list-only", action="store_true", help="only list images, download nothing")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))