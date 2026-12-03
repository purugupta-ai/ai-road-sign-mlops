import csv
import json
from pathlib import Path

from PIL import Image

from src.validation.issues import CRITICAL, WARNING, IssueLog
from src.validation.raw_integrity import check_raw_integrity, load_manifest, sha256_file


def make_dataset(root: Path, n: int = 2) -> None:
    """Build a tiny, fully consistent fake raw dataset."""
    images, anns = root / "images", root / "annotations"
    images.mkdir(parents=True)
    anns.mkdir(parents=True)
    rows = []
    for i in range(n):
        image_id = f"id{i}"
        img_path = images / f"img{i}.png"
        Image.new("RGB", (20, 10), (i * 40, 0, 0)).save(img_path)
        (anns / f"{image_id}.json").write_text(
            json.dumps({"image": {"id": image_id, "name": f"img{i}.png"}}), encoding="utf-8")
        rows.append({"image_id": image_id, "original_name": f"img{i}.png",
                     "saved_filename": f"img{i}.png", "annotation_file": f"{image_id}.json",
                     "status": "ok", "bytes": img_path.stat().st_size, "sha256": sha256_file(img_path)})
    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (root / "search_index.json").write_text(
        json.dumps({"results": [{"id": r["image_id"]} for r in rows]}), encoding="utf-8")
    (root / "source_metadata.json").write_text(json.dumps({
        "counts": {"roboflow_reported_total": n},
        "generated_dataset_version_used": False,
        "roboflow_preprocessing_or_augmentation_used": False}), encoding="utf-8")


def check(root: Path, verify: bool = True):
    log = IssueLog()
    summary = check_raw_integrity(root, "images", "annotations", load_manifest(root), verify, log)
    return log, summary


def test_clean_dataset_passes(tmp_path):
    make_dataset(tmp_path)
    log, summary = check(tmp_path)
    assert log.items == []
    assert summary["manifest_rows"] == 2 and len(summary["dataset_fingerprint"]) == 64


def test_fingerprint_is_stable_and_changes_when_an_annotation_changes(tmp_path):
    make_dataset(tmp_path)
    _, first = check(tmp_path)
    _, again = check(tmp_path)
    assert first["dataset_fingerprint"] == again["dataset_fingerprint"]
    ann = tmp_path / "annotations" / "id0.json"
    ann.write_text(json.dumps({"image": {"id": "id0", "name": "img0.png", "edited": True}}), encoding="utf-8")
    _, changed = check(tmp_path)
    assert changed["dataset_fingerprint"] != first["dataset_fingerprint"]


def test_silent_content_change_is_caught_by_checksum(tmp_path):
    make_dataset(tmp_path)
    path = tmp_path / "images" / "img0.png"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF                               # same size, different content
    path.write_bytes(bytes(data))
    log, _ = check(tmp_path)
    assert "checksum_mismatch" in log.checks() and log.has_critical
    log_fast, _ = check(tmp_path, verify=False)    # documented trade-off of the fast mode
    assert "checksum_mismatch" not in log_fast.checks()


def test_size_change_is_caught_even_without_checksums(tmp_path):
    make_dataset(tmp_path)
    with open(tmp_path / "images" / "img1.png", "ab") as fh:
        fh.write(b"x")
    log, _ = check(tmp_path, verify=False)
    assert "size_mismatch" in log.checks()


def test_missing_files_are_critical(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "annotations" / "id0.json").unlink()
    (tmp_path / "images" / "img1.png").unlink()
    log, _ = check(tmp_path)
    assert {"missing_annotation_file", "missing_image_file"} <= log.checks()


def test_leftover_part_file_is_critical(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "images" / "img0.png.part").write_bytes(b"half")
    log, _ = check(tmp_path)
    assert "leftover_part_file" in log.checks()


def test_unknown_extra_file_is_a_warning(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "images" / "stranger.jpg").write_bytes(b"x")
    log, _ = check(tmp_path)
    assert {i.severity for i in log.items if i.check == "orphan_file"} == {WARNING}


def test_provenance_flag_must_confirm_no_generated_version(tmp_path):
    make_dataset(tmp_path)
    meta_path = tmp_path / "source_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["generated_dataset_version_used"] = True
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    log, _ = check(tmp_path)
    assert {i.severity for i in log.items if i.check == "generated_version_flag"} == {CRITICAL}


def test_index_must_match_manifest(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "search_index.json").write_text(json.dumps({"results": [{"id": "id0"}]}), encoding="utf-8")
    log, _ = check(tmp_path)
    assert "index_manifest_mismatch" in log.checks()