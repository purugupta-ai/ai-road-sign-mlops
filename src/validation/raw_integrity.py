"""Verify that data/raw is complete and unchanged compared with manifest.csv."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.validation.issues import CRITICAL, WARNING, IssueLog


ROBOFLOW = "roboflow"
EXTRA_MANIFEST = "manifest_extra.csv"      # images added by import adapters (see src/ingestion/import_folder.py)


def load_manifest(raw_dir: Path) -> list[dict]:
    """All images: the Roboflow manifest plus, when present, the manifest of imported batches.

    Every row gets `source` and `batch_id` (Roboflow rows: "roboflow").
    """
    path = raw_dir / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.setdefault("source", ROBOFLOW)
        r.setdefault("batch_id", ROBOFLOW)
    extra = raw_dir / EXTRA_MANIFEST
    if extra.is_file():
        with open(extra, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def check_raw_integrity(raw_dir: Path, images_subdir: str, annotations_subdir: str,
                        rows: list[dict], verify_checksums: bool, log: IssueLog) -> dict:
    """Check files, sizes, checksums, pairing and provenance flags. Returns a summary."""
    images_dir = raw_dir / images_subdir
    ann_dir = raw_dir / annotations_subdir
    for folder in (images_dir, ann_dir):
        if not folder.is_dir():
            log.add("missing_directory", CRITICAL, "", f"folder not found: {folder.name}")

    ids = [r["image_id"] for r in rows]
    for value, n in Counter(ids).items():
        if n > 1:
            log.add("duplicate_image_id", CRITICAL, value, f"image id appears {n} times in the manifest")
    for value, n in Counter(r["saved_filename"].lower() for r in rows).items():
        if n > 1:
            log.add("duplicate_saved_filename", CRITICAL, "", f"file name {value} appears {n} times")

    part_files = sorted(raw_dir.rglob("*.part"))
    for p in part_files:
        log.add("leftover_part_file", CRITICAL, "", f"unfinished download file: {p.name}")

    fingerprint_lines = []
    images_found = annotations_found = 0
    for r in rows:
        image_id = r["image_id"]
        if r.get("status") != "ok":
            log.add("manifest_status_not_ok", CRITICAL, image_id,
                    f"status={r.get('status')!r} {r.get('error', '')}")

        img_path = images_dir / r["saved_filename"]
        img_sha = r.get("sha256", "")
        if not img_path.is_file():
            log.add("missing_image_file", CRITICAL, image_id, f"missing: {r['saved_filename']}")
        else:
            images_found += 1
            try:
                expected_bytes = int(r["bytes"])
            except (KeyError, ValueError):
                expected_bytes = None
            if expected_bytes is None or img_path.stat().st_size != expected_bytes:
                log.add("size_mismatch", CRITICAL, image_id, f"{r['saved_filename']}: size differs from manifest")
            elif verify_checksums and sha256_file(img_path) != img_sha:
                log.add("checksum_mismatch", CRITICAL, image_id,
                        f"{r['saved_filename']}: content differs from manifest checksum")

        ann_path = ann_dir / r["annotation_file"]
        ann_sha = "missing"
        if not ann_path.is_file():
            log.add("missing_annotation_file", CRITICAL, image_id, f"missing: {r['annotation_file']}")
        else:
            annotations_found += 1
            data = ann_path.read_bytes()
            ann_sha = hashlib.sha256(data).hexdigest()
            try:
                parsed = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                log.add("annotation_json_unreadable", CRITICAL, image_id, f"{r['annotation_file']}: not valid JSON")
            else:
                block = parsed.get("image") if isinstance(parsed, dict) else None
                if not isinstance(block, dict) or str(block.get("id")) != image_id:
                    log.add("annotation_id_mismatch", CRITICAL, image_id,
                            f"{r['annotation_file']}: does not describe image {image_id}")
        fingerprint_lines.append(f"{image_id}:{img_sha}:{ann_sha}")

    # Files on disk that the manifest does not know about
    for folder, known in ((images_dir, {r["saved_filename"] for r in rows}),
                          (ann_dir, {r["annotation_file"] for r in rows})):
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and not p.name.endswith(".part") and p.name not in known:
                    log.add("orphan_file", WARNING, "", f"not in manifest: {folder.name}/{p.name}")

    # Roboflow-only checks look at the Roboflow rows; imported batches have no Roboflow listing
    roboflow_ids = [r["image_id"] for r in rows if r.get("source", ROBOFLOW) == ROBOFLOW]
    # The saved Roboflow listing must agree with the manifest
    index = _read_json(raw_dir / "search_index.json")
    if index is None:
        log.add("missing_search_index", CRITICAL, "", "search_index.json missing or unreadable")
    else:
        index_ids = {r.get("id") for r in index.get("results", [])}
        if index_ids != set(roboflow_ids):
            log.add("index_manifest_mismatch", CRITICAL, "",
                    f"search index lists {len(index_ids)} images, manifest lists {len(set(roboflow_ids))}")
    if sorted(raw_dir.glob("search_index_*.json")):
        log.add("dataset_changed_since_first_ingestion", WARNING, "",
                "Roboflow data changed between ingestions; review before trusting old splits")

    # Provenance flags written by the ingestion stage
    meta = _read_json(raw_dir / "source_metadata.json")
    if meta is None:
        log.add("missing_source_metadata", CRITICAL, "", "source_metadata.json missing or unreadable")
    else:
        reported = (meta.get("counts") or {}).get("roboflow_reported_total")
        if reported != len(roboflow_ids):
            log.add("total_mismatch", CRITICAL, "",
                    f"Roboflow reported {reported}, manifest has {len(roboflow_ids)}")
        if meta.get("generated_dataset_version_used") is not False:
            log.add("generated_version_flag", CRITICAL, "", "metadata does not confirm that no generated version was used")
        if meta.get("roboflow_preprocessing_or_augmentation_used") is not False:
            log.add("roboflow_preprocessing_flag", CRITICAL, "", "metadata does not confirm that no Roboflow preprocessing was used")

    fingerprint = hashlib.sha256("\n".join(sorted(fingerprint_lines)).encode("utf-8")).hexdigest()
    return {
        "manifest_rows": len(rows), "image_files_found": images_found,
        "annotation_files_found": annotations_found, "leftover_part_files": len(part_files),
        "checksums_verified": bool(verify_checksums), "dataset_fingerprint": fingerprint,
    }