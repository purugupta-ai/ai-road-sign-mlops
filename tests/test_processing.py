import csv
import json

import pytest
import yaml
from PIL import Image

from src.processing.build_dataset import (
    box_corners, content_box, expand_box, parse_args, run, shift_box, shift_polygon, yolo_box_line,
    yolo_polygon_line,
)


# ----------------------------------------------------------------------- geometry
def padded(width=200, height=100, bar=20, value=0):
    image = Image.new("RGB", (width, height), (value, value, value))
    image.paste(Image.new("RGB", (width - 2 * bar, height), (180, 160, 140)), (bar, 0))
    return image


def test_content_box_finds_the_picture_between_black_bars():
    assert content_box(padded(), 10, 0.3) == (20, 0, 180, 100)


def test_content_box_leaves_unpadded_dark_and_suspicious_images_alone():
    assert content_box(Image.new("RGB", (50, 50), (120, 120, 120)), 10, 0.3) is None      # no bars
    assert content_box(Image.new("RGB", (50, 50), (0, 0, 0)), 10, 0.3) is None            # all dark
    tiny = Image.new("RGB", (100, 100), (0, 0, 0))
    tiny.paste(Image.new("RGB", (10, 10), (200, 200, 200)), (40, 40))
    assert content_box(tiny, 10, 0.3) is None                                             # would keep 1 percent


def test_shift_box_moves_and_clips_and_reports_how_much_is_kept():
    box, kept = shift_box((30, 10, 70, 50), 20, 0, 160, 100)
    assert box == (10, 10, 50, 50) and kept == 1.0
    box, kept = shift_box((10, 10, 50, 50), 20, 0, 160, 100)          # sticks 10px into the cut bar
    assert box == (0, 10, 30, 50) and kept == pytest.approx(0.75)
    assert shift_box((0, 0, 10, 10), 50, 50, 100, 100)[1] == 0.0       # entirely inside the bar


def test_shift_polygon_clamps_to_the_new_image():
    assert shift_polygon([(10, 10), (60, 10), (60, 60)], 20, 0, 40, 100) == [(0, 10), (40, 10), (40, 60)]


def test_expand_box_adds_a_relative_margin_and_stays_inside():
    assert expand_box((40, 40, 60, 60), 0.1, 100, 100) == (38, 38, 62, 62)
    assert expand_box((0, 0, 20, 20), 0.5, 100, 100) == (0, 0, 30, 30)


def test_yolo_lines_are_normalised():
    assert yolo_box_line(1, (20, 10, 60, 50), 100, 100) == "1 0.400000 0.300000 0.400000 0.400000"
    assert yolo_polygon_line(0, [(0, 0), (50, 0), (50, 100)], 100, 100) == "0 0.000000 0.000000 0.500000 0.000000 0.500000 1.000000"
    assert box_corners((1, 2, 3, 4)) == [(1, 2), (3, 2), (3, 4), (1, 4)]


# ----------------------------------------------------------------------- end to end
def write_csv_file(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


LABELS = {"Reflective": 0, "Non-Reflective": 1}


def build_project(root, n=12):
    raw, validated, splits = root / "raw", root / "validated", root / "splits"
    for d in (raw / "images", raw / "annotations", validated, splits):
        d.mkdir(parents=True)
    manifest, objects, letterbox, assignments = [], [], [], []
    split_names = ["train"] * (n - 4) + ["val", "val", "test", "test"]
    for i in range(n):
        image_id = f"img{i:02d}"
        bars = i % 3 == 0                                            # every third image is padded
        image = padded(200, 100, 20) if bars else Image.new("RGB", (200, 100), (150, 140, 130))
        image.save(raw / "images" / f"{image_id}.jpg", quality=95)
        label = "Non-Reflective" if i % 2 else "Reflective"
        box = (60, 20, 120, 70)
        polygon = [[60, 20], [120, 20], [120, 70], [60, 70]] if i % 4 == 0 else None
        raw_box = {"label": label, "x": 90, "y": 45, "width": 60, "height": 50}
        if polygon:
            raw_box["points"] = polygon
        annotation = {"image": {"id": image_id, "name": f"{image_id}.jpg",
                                "annotation": {"width": 200, "height": 100, "boxes": [raw_box]}}}
        (raw / "annotations" / f"{image_id}.json").write_text(json.dumps(annotation), encoding="utf-8")
        manifest.append({"image_id": image_id, "original_name": f"{image_id}.jpg", "saved_filename": f"{image_id}.jpg",
                         "annotation_file": f"{image_id}.json", "sha256": f"s{i}", "roboflow_split": "train"})
        objects.append({"image_id": image_id, "image_name": f"{image_id}.jpg", "obj_index": 0, "label": label,
                        "class_id": LABELS[label], "img_w": 200, "img_h": 100,
                        "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3]})
        letterbox.append({"image_id": image_id, "letterboxed": str(bars)})
        assignments.append({"image_id": image_id, "image_name": f"{image_id}.jpg", "split": split_names[i]})
    assignments.append({"image_id": "imgX", "image_name": "x.jpg", "split": "excluded"})
    write_csv_file(raw / "manifest.csv", manifest)
    write_csv_file(validated / "labels_curated.csv", objects)
    write_csv_file(validated / "letterbox.csv", letterbox)
    write_csv_file(splits / "split_assignments.csv", assignments)

    metrics = {"objects": {s: {l: 0 for l in LABELS} for s in ("train", "val", "test")}}
    for a, o in zip(assignments, objects):
        metrics["objects"][a["split"]][o["label"]] += 1
    (splits / "split_summary.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")

    config = {
        "paths": {"raw_dir": str(raw), "images_subdir": "images", "annotations_subdir": "annotations",
                  "validated_dir": str(validated), "reports_dir": str(root / "reports")},
        "class_names": {0: "Reflective", 1: "Non-Reflective"},
        "letterbox": {"black_max_value": 10, "min_pad_fraction": 0.02, "thumb_max_side": 128},
        "split": {"out_dir": str(splits)},
        "processing": {"out_dir": str(root / "processed"), "jpeg_quality": 95, "max_side": 150, "crop_bars": True,
                       "min_content_fraction": 0.3, "min_object_retention": 0.5, "crop_margin": 0.1,
                       "min_crop_side_px": 24, "min_box_side_px": 2.0},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def read_csv_file(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_run_builds_a_consistent_dataset(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0
    out = tmp_path / "processed"
    images = {r["image_id"]: r for r in read_csv_file(out / "processed_images.csv")}
    assert len(images) == 12 and "imgX" not in images

    padded_row = images["img00"]                                       # bars were cut: 200 -> 160 wide, scaled to 150
    assert padded_row["bars_cropped"] == "True" and padded_row["crop_x0"] == "20" and padded_row["crop_x1"] == "180"
    assert padded_row["width"] == "150" and padded_row["orig_width"] == "200"
    assert images["img01"]["bars_cropped"] == "False" and images["img01"]["width"] == "150"

    label = (out / "yolo" / "labels" / "train" / "img00.txt").read_text(encoding="utf-8").split()
    assert label[0] == "0" and float(label[1]) == pytest.approx((90 - 20) / 160, abs=1e-5)       # shifted by the 20px bar
    assert (out / "yolo" / "polygons" / "train" / "img00.txt").is_file()
    polygon = (out / "yolo" / "polygons" / "train" / "img01.txt").read_text(encoding="utf-8").split()
    assert len(polygon) == 1 + 8                                                                 # rectangle -> 4 corners

    crops = read_csv_file(out / "crops.csv")
    assert len(crops) == 12 and all((out / "crops" / c["file"]).is_file() for c in crops)
    assert {c["split"] for c in crops} == {"train", "val", "test"}
    yaml_text = (out / "yolo" / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text and "path:" not in yaml_text

    summary = json.loads((tmp_path / "reports" / "processing_report.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "PASS" and summary["bars_cropped"] == 4
    assert summary["residual_padding"]["flagged"] == 0                                           # shortcut removed
    assert (tmp_path / "reports" / "processing_report.md").is_file()


def test_run_is_reproducible(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0
    first = (tmp_path / "processed" / "yolo" / "images" / "train" / "img00.jpg").read_bytes()
    assert run(parse_args(["--config", str(config_path)])) == 0
    assert (tmp_path / "processed" / "yolo" / "images" / "train" / "img00.jpg").read_bytes() == first


def test_objects_cut_away_with_the_bars_are_logged_and_checked(tmp_path):
    config_path = build_project(tmp_path)
    rows = read_csv_file(tmp_path / "validated" / "labels_curated.csv")
    for r in rows:
        if r["image_id"] == "img03":                      # a padded image whose only box lies inside the left bar
            r["x_min"], r["x_max"] = 0, 15
    write_csv_file(tmp_path / "validated" / "labels_curated.csv", rows)
    assert run(parse_args(["--config", str(config_path)])) == 1                       # image loses all objects
    log = read_csv_file(tmp_path / "processed" / "processing_log.csv")
    assert any(e["action"] == "object_dropped_by_crop" and e["image_id"] == "img03" for e in log)
    assert any(e["action"] == "image_without_objects" for e in log)


def test_size_mismatch_between_image_and_annotation_is_an_error(tmp_path):
    config_path = build_project(tmp_path)
    Image.new("RGB", (100, 200), (120, 120, 120)).save(tmp_path / "raw" / "images" / "img01.jpg")   # rotated frame
    assert run(parse_args(["--config", str(config_path)])) == 1
    log = read_csv_file(tmp_path / "processed" / "processing_log.csv")
    assert any(e["action"] == "size_mismatch" and e["image_id"] == "img01" for e in log)


def test_refuses_an_output_folder_that_would_delete_source_data(tmp_path):
    config_path = build_project(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["processing"]["out_dir"] = config["paths"]["validated_dir"]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert run(parse_args(["--config", str(config_path)])) == 1
    assert (tmp_path / "validated" / "labels_curated.csv").is_file()


# ----------------------------------------------------------------------- bar threshold and reasons
from src.processing.build_dataset import content_box_result  # noqa: E402


def test_a_faint_edge_above_black_is_only_cut_with_a_higher_threshold():
    image = padded(200, 100, 20)                                  # black bars
    image.paste(Image.new("RGB", (160, 3), (18, 18, 18)), (20, 97))   # a faint dark strip under the picture
    assert content_box(image, 10, 0.3) == (20, 0, 180, 100)       # strip counts as content at threshold 10
    assert content_box(image, 24, 0.3) == (20, 0, 180, 97)        # and is cut at threshold 24


def test_the_reason_for_not_cutting_is_given():
    assert "entirely dark" in content_box_result(Image.new("RGB", (50, 50), (0, 0, 0)), 10, 0.3)[1]
    assert "less than the safety limit" in content_box_result(
        (lambda im: (im.paste(Image.new("RGB", (10, 10), (200, 200, 200)), (40, 40)), im)[1])(
            Image.new("RGB", (100, 100), (0, 0, 0))), 10, 0.3)[1]
    assert "no black bars" in content_box_result(Image.new("RGB", (50, 50), (120, 120, 120)), 10, 0.3)[1]
