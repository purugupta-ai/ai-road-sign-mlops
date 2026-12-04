import csv
import json
import re
from collections import Counter

import yaml

from src.data_splitting.make_split import (
    SPLITS, assign_groups, check_gates, group_features, make_groups, parse_args, run,
    sequence_key, verify_split,
)

SEQ = re.compile(r"^(?P<key>.+?)[_-](?:mp4|mov|avi|mkv)-\d+\.[A-Za-z0-9]+$")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
POSITIVE = "Non-Reflective"


def test_sequence_key_extracts_the_video_name():
    assert sequence_key("VID20240213120524_mp4-0044.jpg", SEQ) == "VID20240213120524"
    assert sequence_key("5eaf9a1b-4340-4ad9-a084-2af7a09ee2a4_mov-0001.jpg", SEQ) == "5eaf9a1b-4340-4ad9-a084-2af7a09ee2a4"
    assert sequence_key("IMG-20250906-WA0530.jpg", SEQ) is None
    assert sequence_key("d1699.jpg", SEQ) is None


def test_groups_merge_close_pairs_and_video_frames():
    ids = ["a", "b", "c", "d", "e", "f"]
    names = {"a": "x1.jpg", "b": "x2.jpg", "c": "x3.jpg", "d": "V_mp4-1.jpg", "e": "V_mp4-2.jpg", "f": "x6.jpg"}
    pairs = [("a", "b", 5, "identity"), ("b", "c", 40, "identity"), ("e", "f", 3, "hflip"),
             ("a", "zzz", 1, "identity")]                      # zzz is not an included image
    group = make_groups(ids, names, pairs, 32, SEQ)
    assert group["a"] == group["b"] and group["c"] != group["a"]
    assert group["d"] == group["e"] == group["f"]
    assert all(g.startswith("s") for g in group.values())


def make_features(n=300):
    features = {}
    for i in range(n):
        family = "a" if i % 3 else "b"
        label = POSITIVE if i % 4 == 0 else "Reflective"
        info = {f"i{i}": {"family": family, "counts": Counter({label: 1})}}
        features[f"g{i:03d}"] = group_features([f"i{i}"], info)
    return features


def assign(features, forced=frozenset(), seed=42):
    return assign_groups(features, set(forced), RATIOS, seed, POSITIVE, 2.0, 0.5)


def test_assignment_is_close_to_the_target_ratios():
    result = assign(make_features())
    counts = Counter(result.values())
    assert set(counts) == set(SPLITS)
    assert abs(counts["train"] - 210) <= 3
    assert abs(counts["val"] - 45) <= 3 and abs(counts["test"] - 45) <= 3
    positive = Counter(result[f"g{i:03d}"] for i in range(300) if i % 4 == 0)          # 75 positive images
    assert 6 <= positive["val"] <= 14 and 6 <= positive["test"] <= 14                 # target 11.25 of 75


def test_forced_groups_stay_in_train():
    result = assign(make_features(), forced={"g000", "g004", "g008"})
    assert result["g000"] == result["g004"] == result["g008"] == "train"


def test_assignment_is_reproducible_and_depends_on_the_seed():
    features = make_features()
    assert assign(features, seed=42) == assign(features, seed=42)
    assert assign(features, seed=42) != assign(features, seed=7)


def base():
    return dict(image_split={"a": "train", "b": "train", "c": "val", "d": "test", "x": "excluded"},
                image_group={"a": "s1", "b": "s1", "c": "s2", "d": "s3"},
                included_ids={"a", "b", "c", "d"}, excluded_ids={"x"}, review_ids={"a"}, pairs=[],
                max_bits=32, sha256={"a": "1", "b": "2", "c": "3", "d": "4"},
                objects_per_image={"a": 1, "b": 1, "c": 2, "d": 1})


def problems_with(**changes):
    args = base()
    for key, value in changes.items():
        if key == "split_change":
            args["image_split"] = {**args["image_split"], **value}
        elif key == "drop":
            args["image_split"] = {k: v for k, v in args["image_split"].items() if k != value}
        else:
            args[key] = value
    return verify_split(**args)


def test_a_clean_split_has_no_problems():
    assert problems_with() == []


def test_verify_catches_a_group_spanning_splits():
    assert any("spans" in p for p in problems_with(split_change={"b": "val"}))


def test_verify_catches_a_look_alike_pair_across_splits_but_not_beyond_the_threshold():
    assert any("look-alike" in p for p in problems_with(pairs=[("c", "d", 10, "identity")]))
    assert problems_with(pairs=[("c", "d", 40, "identity")]) == []


def test_verify_catches_a_review_image_outside_train():
    assert any("review-list" in p for p in problems_with(review_ids={"d"}))


def test_verify_catches_unassigned_empty_excluded_and_identical_files():
    assert any("not assigned" in p for p in problems_with(drop="c"))
    assert any("no kept object" in p for p in problems_with(objects_per_image={"a": 1, "b": 1, "c": 0, "d": 1}))
    assert any("not marked as excluded" in p for p in problems_with(split_change={"x": "train"}))
    assert any("identical file" in p for p in problems_with(sha256={"a": "1", "b": "2", "c": "9", "d": "9"}))


GATES = {"max_image_share_error": 0.03, "max_object_share_error": 0.05, "min_positive_objects_val_test": 10}
LABELS = ["Reflective", POSITIVE]


def metrics(images, positive):
    return {"images": images,
            "objects": {s: {"Reflective": images[s] * 3, POSITIVE: positive[s]} for s in SPLITS}}


def test_gates_pass_and_fail():
    good = metrics({"train": 70, "val": 15, "test": 15}, {"train": 70, "val": 15, "test": 15})
    assert check_gates(good, RATIOS, LABELS, POSITIVE, GATES) == []
    few = metrics({"train": 70, "val": 15, "test": 15}, {"train": 90, "val": 5, "test": 15})
    assert any("only 5" in p for p in check_gates(few, RATIOS, LABELS, POSITIVE, GATES))
    skew = metrics({"train": 50, "val": 25, "test": 25}, {"train": 70, "val": 15, "test": 15})
    assert any("of the images" in p for p in check_gates(skew, RATIOS, LABELS, POSITIVE, GATES))


# ---------------------------------------------------------------------------
# End-to-end run on a small synthetic project
# ---------------------------------------------------------------------------
def write_csv_file(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_project(root, min_positive=2):
    raw, validated = root / "raw", root / "validated"
    raw.mkdir()
    validated.mkdir()
    images, objects, manifest, letterbox = [], [], [], []
    for i in range(120):
        image_id = f"img{i:03d}"
        if i < 3:
            name = f"VID1_mp4-{i:04d}.jpg"
        elif i < 60:
            name = f"d{i:04d}.jpg"
        else:
            name = f"{i:04d}.jpg"
        positive = (i < 60 and i % 4 != 0) or (i >= 60 and i % 5 == 0)
        label = POSITIVE if positive else "Reflective"
        images.append({"image_id": image_id, "image_name": name, "included": "True",
                       "exclusion_reason": "", "n_objects_kept": 1})
        objects.append({"image_id": image_id, "image_name": name, "obj_index": 0, "label": label})
        manifest.append({"image_id": image_id, "original_name": name, "saved_filename": name,
                         "annotation_file": f"{image_id}.json", "sha256": f"sha{i:03d}", "roboflow_split": "train"})
        letterbox.append({"image_id": image_id, "letterboxed": "False"})
    images.append({"image_id": "imgX", "image_name": "excluded.jpg", "included": "False",
                   "exclusion_reason": "test", "n_objects_kept": 0})
    manifest.append({"image_id": "imgX", "original_name": "excluded.jpg", "saved_filename": "excluded.jpg",
                     "annotation_file": "imgX.json", "sha256": "shaX", "roboflow_split": "train"})
    write_csv_file(validated / "images_curated.csv", images)
    write_csv_file(validated / "labels_curated.csv", objects)
    write_csv_file(validated / "letterbox.csv", letterbox)
    write_csv_file(raw / "manifest.csv", manifest)
    write_csv_file(validated / "near_duplicate_pairs.csv", [
        {"image_id_a": "img010", "image_id_b": "img011", "distance": 5, "matched_variant": "identity"},
        {"image_id_a": "img020", "image_id_b": "img021", "distance": 30, "matched_variant": "hflip"},
        {"image_id_a": "img030", "image_id_b": "img031", "distance": 50, "matched_variant": "identity"}])
    write_csv_file(validated / "label_review_candidates.csv",
                   [{"image_id": "img070", "image_name": "0070.jpg"}])
    config = {
        "paths": {"raw_dir": str(raw), "images_subdir": "images", "annotations_subdir": "annotations",
                  "validated_dir": str(validated), "reports_dir": str(root / "reports")},
        "class_names": {0: "Reflective", 1: POSITIVE},
        "positive_class": POSITIVE,
        "source_families": [{"name": "d_digits", "regex": r"(?i)^d\d+\."},
                            {"name": "digits_only", "regex": r"^\d+\.jpg$"},
                            {"name": "video_frame", "regex": r"_mp4-\d+"}],
        "split": {"seed": 42, "ratios": dict(RATIOS), "group_max_bits": 32,
                  "sequence_key_regex": SEQ.pattern, "positive_weight": 2.0, "family_weight": 0.5,
                  "out_dir": str(root / "splits"),
                  "gates": {"max_image_share_error": 0.15, "max_object_share_error": 0.25,
                            "min_positive_objects_val_test": min_positive}},
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_run_end_to_end_is_reproducible_and_respects_the_rules(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0

    out = tmp_path / "splits" / "split_assignments.csv"
    with open(out, newline="", encoding="utf-8") as fh:
        by_id = {r["image_id"]: r for r in csv.DictReader(fh)}
    assert len(by_id) == 121
    assert by_id["imgX"]["split"] == "excluded"
    assert by_id["img070"]["split"] == "train"                                        # review list
    assert len({by_id[f"img00{i}"]["split"] for i in range(3)}) == 1                  # frames of one video
    assert by_id["img010"]["split"] == by_id["img011"]["split"]                       # close pair
    assert by_id["img020"]["split"] == by_id["img021"]["split"]                       # close pair (flipped)
    assert {r["split"] for r in by_id.values()} == {"train", "val", "test", "excluded"}

    first = out.read_bytes()
    assert run(parse_args(["--config", str(config_path)])) == 0
    assert out.read_bytes() == first
    assert (tmp_path / "reports" / "split_report.md").is_file()


def test_run_fails_when_a_gate_cannot_be_met(tmp_path):
    config_path = build_project(tmp_path, min_positive=10 ** 6)
    assert run(parse_args(["--config", str(config_path)])) == 1

# ---------------------------------------------------------------------------
# Frozen splits: adding data later must not move anything that is already assigned
# ---------------------------------------------------------------------------
from src.data_splitting.make_split import freeze_plan, load_previous_split  # noqa: E402


def read_split(root):
    with open(root / "splits" / "split_assignments.csv", newline="", encoding="utf-8") as fh:
        return {r["image_id"]: r["split"] for r in csv.DictReader(fh)}


def append_csv_rows(path, rows):
    with open(path, newline="", encoding="utf-8") as fh:
        fieldnames = csv.DictReader(fh).fieldnames
    with open(path, "a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=fieldnames).writerows(rows)


def add_images(root, specs, pairs=()):
    """Add images (id, name, label) to the synthetic project, as a later batch of data would."""
    validated, raw = root / "validated", root / "raw"
    for image_id, name, label in specs:
        append_csv_rows(validated / "images_curated.csv",
                        [{"image_id": image_id, "image_name": name, "included": "True",
                          "exclusion_reason": "", "n_objects_kept": 1}])
        append_csv_rows(validated / "labels_curated.csv",
                        [{"image_id": image_id, "image_name": name, "obj_index": 0, "label": label}])
        append_csv_rows(validated / "letterbox.csv", [{"image_id": image_id, "letterboxed": "False"}])
        append_csv_rows(raw / "manifest.csv",
                        [{"image_id": image_id, "original_name": name, "saved_filename": name,
                          "annotation_file": f"{image_id}.json", "sha256": f"sha-{image_id}",
                          "roboflow_split": "train"}])
    if pairs:
        append_csv_rows(validated / "near_duplicate_pairs.csv",
                        [{"image_id_a": a, "image_id_b": b, "distance": d, "matched_variant": "identity"}
                         for a, b, d in pairs])


def test_freeze_plan_follows_old_members_and_reports_conflicts():
    members = {"s1": ["a", "b"], "s2": ["c"], "s3": ["d", "e"]}
    fixed, conflicts = freeze_plan(members, {"a": "val", "d": "train", "e": "test"})
    assert fixed == {"s1": "val", "s3": "train"} and "s2" not in fixed
    assert len(conflicts) == 1 and "s3" in conflicts[0]


def test_load_previous_split_ignores_excluded_and_missing_files(tmp_path):
    assert load_previous_split(tmp_path / "nothing.csv") == {}
    write_csv_file(tmp_path / "p.csv", [{"image_id": "a", "split": "val"}, {"image_id": "b", "split": "excluded"}])
    assert load_previous_split(tmp_path / "p.csv") == {"a": "val"}


def test_adding_data_keeps_every_old_assignment_and_follows_look_alikes(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0
    before = read_split(tmp_path)

    new = [(f"img{i}", f"d{i:04d}.jpg", POSITIVE if i % 3 == 0 else "Reflective") for i in range(200, 230)]
    new.append(("img300", "new_copy.jpg", "Reflective"))
    add_images(tmp_path, new, pairs=[("img010", "img300", 3)])
    assert run(parse_args(["--config", str(config_path)])) == 0
    after = read_split(tmp_path)

    assert all(after[i] == s for i, s in before.items())                     # nothing old moved
    assert after["img300"] == before["img010"]                               # look-alike follows its twin
    assert {after[f"img{i}"] for i in range(200, 230)} <= {"train", "val", "test"}
    summary = json.loads((tmp_path / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["frozen"]["kept"] == 120 and summary["frozen"]["new"] == 31


def test_a_new_image_that_bridges_two_old_splits_is_reported_not_hidden(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0
    before = read_split(tmp_path)
    a = next(i for i in before if before[i] == "val")
    b = next(i for i in before if before[i] == "test")
    add_images(tmp_path, [("img400", "bridge.jpg", "Reflective")], pairs=[(a, "img400", 2), (b, "img400", 2)])
    assert run(parse_args(["--config", str(config_path)])) == 1
    assert read_split(tmp_path)[a] == "val" and read_split(tmp_path)[b] == "test"        # still not moved


def test_rebuild_ignores_the_old_split_and_says_so(tmp_path):
    config_path = build_project(tmp_path)
    assert run(parse_args(["--config", str(config_path)])) == 0
    assert run(parse_args(["--config", str(config_path), "--rebuild"])) == 0
    summary = json.loads((tmp_path / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["rebuilt"] is True and summary["frozen"] is None
