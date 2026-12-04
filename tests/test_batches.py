import csv
import json

import pytest
import yaml
from PIL import Image

from src.ingestion.import_folder import parse_args as import_args
from src.ingestion.import_folder import parse_label_text, run as import_run, upright_size
from src.validation.batches_report import build_report, flags_for, parse_args as report_args, run as report_run
from src.validation.common import PROJECT_ROOT
from src.validation.issues import IssueLog
from src.validation.raw_integrity import check_raw_integrity, load_manifest

CLASSES = {0: "Reflective", 1: "Non-Reflective"}


# ----------------------------------------------------------------------- label parsing
def test_boxes_and_polygons_are_converted_to_pixels():
    text = "1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.5 0.1 0.5 0.5\n"
    objects, problems = parse_label_text(text, CLASSES, 200, 100)
    assert problems == []
    assert objects[0] == {"label": "Non-Reflective", "x": 100.0, "y": 50.0, "width": 40.0, "height": 40.0}
    polygon = objects[1]
    assert polygon["label"] == "Reflective" and polygon["points"][0] == [20.0, 10.0]
    assert (polygon["x"], polygon["y"], polygon["width"], polygon["height"]) == (60.0, 30.0, 80.0, 40.0)


def test_bad_label_lines_are_reported_not_guessed():
    for line in ("2 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2", "0 1.5 0.5 0.2 0.2", "a b c d e", "0 0.5 0.5 0.0 0.2"):
        objects, problems = parse_label_text(line, CLASSES, 100, 100)
        assert objects == [] and len(problems) == 1, line


def test_exif_rotated_images_use_the_upright_size():
    assert upright_size({"width": 400, "height": 300, "exif_orientation": 6}) == (300, 400)
    assert upright_size({"width": 400, "height": 300, "exif_orientation": 1}) == (400, 300)
    assert upright_size({"width": 400, "height": 300, "exif_orientation": 0}) == (400, 300)


# ----------------------------------------------------------------------- the adapter, end to end
def write_csv_file(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_config(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir()
    write_csv_file(raw / "manifest.csv", [{"image_id": "rf1", "original_name": "a.jpg", "saved_filename": "a.jpg",
                                           "annotation_file": "rf1.json", "sha256": "x"}])
    config = {"paths": {"raw_dir": str(raw), "images_subdir": "images", "annotations_subdir": "annotations"},
              "class_names": CLASSES}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr("src.ingestion.import_folder.resolve",
                        lambda t: (tmp_path / t) if not str(t).startswith(str(tmp_path)) else __import__("pathlib").Path(t))
    return path, raw


def make_folder(tmp_path, n=3):
    images, labels = tmp_path / "photos", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for i in range(n):
        Image.new("RGB", (80 + i, 60), (10 * i + 50, 100, 150)).save(images / f"p{i}.jpg")
        (labels / f"p{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    Image.new("RGB", (80, 60), (1, 2, 3)).save(images / "no_label.jpg")
    return images, labels


def test_import_creates_a_batch_the_validators_accept(tmp_path, monkeypatch):
    config_path, raw = make_config(tmp_path, monkeypatch)
    images, labels = make_folder(tmp_path)
    args = import_args(["--images", str(images), "--labels", str(labels), "--batch-id", "own_1", "--source", "own_photos",
                        "--licence", "own work", "--config", str(config_path)])
    assert import_run(args) == 1                                      # one image has no label file: reported, not hidden
    rows = load_manifest(raw)
    extra = [r for r in rows if r["batch_id"] == "own_1"]
    assert len(extra) == 3 and all(r["source"] == "own_photos" for r in extra)
    assert [r for r in rows if r["image_id"] == "rf1"][0]["source"] == "roboflow"
    first = extra[0]
    assert first["saved_filename"].startswith("own_1__p") and (raw / "images" / first["saved_filename"]).is_file()
    annotation = json.loads((raw / "annotations" / first["annotation_file"]).read_text(encoding="utf-8"))["image"]
    assert annotation["id"] == first["image_id"] and annotation["annotation"]["width"] == int(first["api_width"])
    registry = list(csv.DictReader(open(tmp_path / "configs" / "batches.csv", newline="", encoding="utf-8")))
    assert registry[0]["batch_id"] == "own_1" and registry[0]["images"] == "3" and registry[0]["licence"] == "own work"

    # the integrity check finds the imported files intact
    log = IssueLog()
    check_raw_integrity(raw, "images", "annotations", extra, True, log)
    assert not {"checksum_mismatch", "missing_image_file", "missing_annotation_file", "size_mismatch",
                "annotation_id_mismatch", "orphan_file"} & set(log.checks())


def test_roboflow_only_checks_ignore_imported_rows(tmp_path, monkeypatch):
    config_path, raw = make_config(tmp_path, monkeypatch)
    (raw / "images" / "a.jpg").write_bytes(b"x")
    (raw / "annotations" / "rf1.json").write_text(json.dumps({"image": {"id": "rf1"}}), encoding="utf-8")
    (raw / "search_index.json").write_text(json.dumps({"results": [{"id": "rf1"}]}), encoding="utf-8")
    (raw / "source_metadata.json").write_text(json.dumps({
        "counts": {"roboflow_reported_total": 1}, "generated_dataset_version_used": False,
        "roboflow_preprocessing_or_augmentation_used": False}), encoding="utf-8")
    images, labels = make_folder(tmp_path)
    import_run(import_args(["--images", str(images), "--labels", str(labels), "--batch-id", "own_1", "--source", "s",
                            "--config", str(config_path)]))
    rows = load_manifest(raw)
    assert len(rows) == 4
    log = IssueLog()
    check_raw_integrity(raw, "images", "annotations", rows, False, log)
    assert "total_mismatch" not in log.checks() and "index_manifest_mismatch" not in log.checks()


def test_importing_twice_adds_nothing(tmp_path, monkeypatch):
    config_path, raw = make_config(tmp_path, monkeypatch)
    images, labels = make_folder(tmp_path)
    argv = ["--images", str(images), "--labels", str(labels), "--batch-id", "own_1", "--source", "s", "--config", str(config_path)]
    import_run(import_args(argv))
    before = (raw / "manifest_extra.csv").read_bytes()
    import_run(import_args(argv))
    assert (raw / "manifest_extra.csv").read_bytes() == before


def test_dry_run_and_bad_batch_ids_write_nothing(tmp_path, monkeypatch):
    config_path, raw = make_config(tmp_path, monkeypatch)
    images, labels = make_folder(tmp_path)
    base = ["--images", str(images), "--labels", str(labels), "--source", "s", "--config", str(config_path)]
    import_run(import_args(base + ["--batch-id", "own_1", "--dry-run"]))
    assert not (raw / "manifest_extra.csv").exists()
    assert import_run(import_args(base + ["--batch-id", "roboflow"])) == 1
    assert import_run(import_args(base + ["--batch-id", "bad id!"])) == 1
    assert not (raw / "manifest_extra.csv").exists()


# ----------------------------------------------------------------------- batches report
def test_flags_name_the_differences():
    batch = {"images": 50, "positive_share": 0.9, "padded_share": 0.0, "median_megapixels": 12.0,
             "median_area_ratio": 0.2, "near_duplicates_of_other_batches": 3}
    rest = {"positive_share": 0.3, "padded_share": 0.0, "median_megapixels": 0.5, "median_area_ratio": 0.2}
    flags = flags_for(batch, rest, "Non-Reflective", 0.15, 20)
    assert any("Non-Reflective share" in f for f in flags) and any("image size" in f for f in flags)
    assert any("look like images of other batches" in f for f in flags)
    assert flags_for({**batch, "images": 5}, rest, "Non-Reflective", 0.15, 20) == ["only 5 images: too few to judge"]


def test_build_report_counts_cross_batch_look_alikes():
    manifest = [{"image_id": "a", "batch_id": "roboflow", "source": "roboflow"},
                {"image_id": "b", "batch_id": "own_1", "source": "own_photos"}]
    ctx = {"objects": {"a": [{"label": "Reflective", "area_ratio": "0.1"}], "b": [{"label": "Non-Reflective", "area_ratio": "0.2"}]},
           "megapixels": {"a": 1.0, "b": 2.0}, "included": {"a": True, "b": True}, "padded": {"a": False, "b": True},
           "split": {"a": "train", "b": "train"}}
    report = build_report(manifest, ctx, [("a", "b", 4), ("a", "b", 90)], 32, "Non-Reflective", 0.15, 1)
    assert report["own_1"]["near_duplicates_of_other_batches"] == 1 and report["roboflow"]["near_duplicates_of_other_batches"] == 1
    assert report["own_1"]["source"] == "own_photos" and report["own_1"]["splits"] == {"train": 1}


def test_report_run_end_to_end(tmp_path):
    raw, validated, splits = tmp_path / "raw", tmp_path / "validated", tmp_path / "splits"
    for d in (raw, validated, splits):
        d.mkdir()
    write_csv_file(raw / "manifest.csv", [{"image_id": "a", "original_name": "a.jpg", "api_width": 100, "api_height": 100}])
    write_csv_file(validated / "images_curated.csv", [{"image_id": "a", "included": "True"}])
    write_csv_file(validated / "labels_curated.csv", [{"image_id": "a", "label": "Reflective", "area_ratio": "0.1"}])
    write_csv_file(validated / "letterbox.csv", [{"image_id": "a", "letterboxed": "False"}])
    write_csv_file(validated / "near_duplicate_pairs.csv", [{"image_id_a": "a", "image_id_b": "a", "distance": 1, "matched_variant": "identity"}])
    write_csv_file(splits / "split_assignments.csv", [{"image_id": "a", "split": "train"}])
    config = {"paths": {"raw_dir": str(raw), "validated_dir": str(validated), "reports_dir": str(tmp_path / "reports")},
              "class_names": CLASSES, "positive_class": "Non-Reflective", "split": {"out_dir": str(splits), "group_max_bits": 32},
              "batches": {"share_gap": 0.15, "min_images": 20}}
    config_path = tmp_path / "c.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert report_run(report_args(["--config", str(config_path)])) == 0
    data = json.loads((tmp_path / "reports" / "batches_report.json").read_text(encoding="utf-8"))
    assert list(data["batches"]) == ["roboflow"] and data["batches"]["roboflow"]["images"] == 1
