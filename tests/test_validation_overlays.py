import csv
import json

import yaml
from PIL import Image

from src.validation.overlays import (
    CAPTION_H, CLASS_COLOURS, RECT_COLOUR, load_upright_rgb, make_sheet, make_tile,
    parse_args, run, shapes_from_raw,
)


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "rotated.jpg"
    Image.new("RGB", (40, 20), (10, 10, 10)).save(path, "JPEG", exif=exif)
    assert load_upright_rgb(path).size == (20, 40)


def test_shapes_separate_polygons_rectangles_and_skip_garbage():
    raw = [
        {"label": "Reflective", "points": [[0, 0], [10, 0], [5, 8]]},
        {"label": "Reflective", "x": "50", "y": "50", "width": "20", "height": "10"},
        {"label": "Reflective", "x": "oops"},
    ]
    shapes = shapes_from_raw(raw)
    assert [s[2] for s in shapes] == ["polygon", "rectangle"]
    assert shapes[1][4] == (40.0, 45.0, 60.0, 55.0)


def test_tile_has_expected_size_and_draws_class_and_rectangle_colours(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (200, 100), (240, 240, 240)).save(path)
    boxes = [
        {"label": "Non-Reflective", "points": [[20, 20], [100, 20], [60, 80]]},
        {"label": "Reflective", "x": "150", "y": "50", "width": "30", "height": "30"},
    ]
    tile = make_tile(path, boxes, "demo", (300, 200))
    assert tile.size == (300, 200 + CAPTION_H)
    colours = {colour for _, colour in tile.getcolors(maxcolors=tile.width * tile.height)}
    assert CLASS_COLOURS["Non-Reflective"] in colours
    assert RECT_COLOUR in colours


def test_crop_mode_returns_a_tile_of_the_same_size(tmp_path):
    path = tmp_path / "b.png"
    Image.new("RGB", (400, 300), (200, 200, 200)).save(path)
    boxes = [{"label": "Reflective", "points": [[100, 100], [140, 100], [120, 150]]}]
    assert make_tile(path, boxes, "zoom", (300, 200), crop=True).size == (300, 200 + CAPTION_H)


def test_sheet_dimensions():
    tile = Image.new("RGB", (30, 20), (255, 255, 255))
    assert make_sheet([tile] * 5, cols=2).size == (60, 60)


# ---------------------------------------------------------------------------
# End-to-end test of run() on a tiny synthetic project (this was missing before)
# ---------------------------------------------------------------------------
def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_fake_project(root):
    raw, validated = root / "raw", root / "validated"
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir()
    validated.mkdir()

    triangle = [[10, 10], [60, 10], [35, 60]]
    specs = {
        "id1": ("a.png", [{"label": "Reflective", "points": triangle}]),
        "id2": ("b.png", [{"label": "Reflective", "x": "100", "y": "50", "width": "30", "height": "30"}]),
        "id3": ("c.png", [{"label": "Non-Reflective", "points": triangle},
                          {"label": "Non-Reflective", "x": "35", "y": "35", "width": "50", "height": "50"}]),
    }
    manifest_rows = []
    for image_id, (filename, boxes) in specs.items():
        Image.new("RGB", (160, 100), (230, 230, 230)).save(raw / "images" / filename)
        (raw / "annotations" / f"{image_id}.json").write_text(
            json.dumps({"image": {"id": image_id, "name": filename, "annotation": {"boxes": boxes}}}),
            encoding="utf-8")
        manifest_rows.append({"image_id": image_id, "original_name": filename,
                              "saved_filename": filename, "annotation_file": f"{image_id}.json"})
    _write_csv(raw / "manifest.csv", ["image_id", "original_name", "saved_filename", "annotation_file"],
               manifest_rows)
    _write_csv(validated / "objects.csv", ["image_id", "label", "kind"], [
        {"image_id": "id1", "label": "Reflective", "kind": "polygon"},
        {"image_id": "id2", "label": "Reflective", "kind": "rectangle"},
        {"image_id": "id3", "label": "Non-Reflective", "kind": "polygon"},
        {"image_id": "id3", "label": "Non-Reflective", "kind": "rectangle"},
    ])
    _write_csv(validated / "images.csv", ["image_id", "needs_transpose", "exif_orientation"], [
        {"image_id": "id1", "needs_transpose": "True", "exif_orientation": "6"},
        {"image_id": "id2", "needs_transpose": "False", "exif_orientation": ""},
        {"image_id": "id3", "needs_transpose": "False", "exif_orientation": ""},
    ])
    _write_csv(validated / "issues.csv", ["check", "image_id"],
               [{"check": "possible_duplicate_object", "image_id": "id3"}])
    _write_csv(validated / "near_duplicate_pairs.csv",
               ["image_id_a", "image_id_b", "distance", "matched_variant", "classes_a", "classes_b"],
               [{"image_id_a": "id1", "image_id_b": "id3", "distance": 4, "matched_variant": "identity",
                 "classes_a": "Reflective", "classes_b": "Non-Reflective"}])

    config = {
        "paths": {"raw_dir": str(raw), "images_subdir": "images", "annotations_subdir": "annotations",
                  "validated_dir": str(validated)},
        "overlays": {"out_dir": str(root / "overlays"), "tile_size": [120, 90], "columns": 2,
                     "rows_per_sheet": 2, "seed": 1, "rectangle_samples_each": 3,
                     "random_per_class": 3, "pair_samples": 2},
        "near_duplicates": {"max_bits_provisional": 24},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_run_writes_every_sheet_and_the_index(tmp_path):
    config_path = _build_fake_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0

    out = tmp_path / "overlays"
    expected = ["1_exif_rotated_1.jpg", "2_rectangles_1.jpg", "3_duplicate_objects_1.jpg",
                "4_random_1.jpg", "5a_pairs_different_class_1.jpg"]
    for name in expected:
        assert (out / name).is_file(), f"missing sheet {name}"
        Image.open(out / name).verify()

    index = (out / "index.txt").read_text(encoding="utf-8")
    assert all(name in index for name in expected)