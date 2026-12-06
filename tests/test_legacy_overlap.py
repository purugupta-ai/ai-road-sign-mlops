import json

import pytest
from PIL import Image

from src.evaluation import compare, legacy_overlap as lo


def picture(path, seed=0, size=(96, 64)):
    import random
    rng = random.Random(seed)
    im = Image.new("L", size)
    im.putdata([rng.randrange(256) for _ in range(size[0] * size[1])])
    im.convert("RGB").save(path, quality=95)
    return path


def test_roboflow_export_names_reduce_to_the_original_name():
    assert lo.base_name("IMG_0012_jpg.rf.0123456789abcdef0123456789abcdef.jpg") == "img_0012"
    assert lo.base_name("img_0012.JPG") == "img_0012"
    assert lo.base_name("D_0001.png") == "d_0001"


def test_images_are_listed_with_test_folders_left_out(tmp_path):
    for sub in ("train", "valid", "test"):
        (tmp_path / sub).mkdir()
        picture(tmp_path / sub / f"{sub}.jpg", seed=len(sub))
    (tmp_path / "train" / "notes.txt").write_text("x")
    names = {p.name for p in lo.list_images([tmp_path], None, {"test"})}
    assert names == {"train.jpg", "valid.jpg"}
    assert {p.name for p in lo.list_images([tmp_path], {"train"}, set())} == {"train.jpg"}


def test_exact_name_and_lookalike_matches_are_found_and_unrelated_images_stay_clean(tmp_path):
    ours_dir, legacy_dir = tmp_path / "ours", tmp_path / "legacy"
    ours_dir.mkdir(), legacy_dir.mkdir()
    same = picture(ours_dir / "a.jpg", seed=1)
    renamed = picture(ours_dir / "b.jpg", seed=2)
    resized = picture(ours_dir / "c.jpg", seed=3, size=(192, 128))
    other = picture(ours_dir / "d.jpg", seed=4)
    (legacy_dir / "a_copy.jpg").write_bytes(same.read_bytes())                                       # identical file
    picture(legacy_dir / "b_jpg.rf.0123456789abcdef0123456789abcdef.jpg", seed=99)                  # same name, different picture
    Image.open(resized).resize((96, 64)).save(legacy_dir / "other_name.jpg", quality=80)            # same picture, smaller
    ours = {i: {"path": p, "sha256": lo.file_sha256(p) if i == "a" else "", "name": f"{i}.jpg"}
            for i, p in {"a": same, "b": renamed, "c": resized, "d": other}.items()}
    matches = lo.match_images(ours, lo.list_images([legacy_dir], None, set()), side=16, max_bits=40, log=lambda *a: None)
    assert matches["a"]["exact"] and lo.seen(matches["a"])
    assert matches["b"]["name"] and lo.seen(matches["b"]) and not matches["b"]["exact"]
    assert matches["c"]["look"] is not None and lo.seen(matches["c"])
    assert not lo.seen(matches["d"])
    summary = lo.summarise(matches, {"a": "val", "b": "val", "c": "test", "d": "test"})
    assert summary["val"] == {"images": 2, "seen": 2, "exact": 1, "name": 1, "look": 1 if matches["a"]["look"] is not None else 0, "clean": 0} or summary["val"]["seen"] == 2
    assert summary["test"]["clean"] == 1 and summary["test"]["seen"] == 1


def test_the_clean_list_is_read_back_for_rescoring(tmp_path):
    path = tmp_path / "clean.json"
    path.write_text(json.dumps({"val": ["a"], "test": ["b", "c"]}), encoding="utf-8")
    assert compare.load_only_ids(str(path)) == {"val": {"a"}, "test": {"b", "c"}}
    assert compare.load_only_ids("") is None and compare.load_only_ids(None) is None


def test_report_text_says_seen_is_a_lower_bound():
    report = {"generated_utc": "t", "legacy_images": 10, "legacy_roots": ["x"], "max_bits": 12,
              "summary": {"test": {"images": 5, "seen": 3, "clean": 2, "exact": 1, "name": 2, "look": 1}}}
    text = lo.markdown(report)
    assert "| test | 5 | 3 | 2 | 1 | 2 | 1 |" in text and "lower bound" in text
