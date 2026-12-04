from src.validation.curate import curate

CLASS_NAMES = {0: "Reflective", 1: "Non-Reflective"}


def obj(image_id, index, label, box, w=1000, h=1000):
    x0, y0, x1, y1 = box
    return {"image_id": image_id, "image_name": image_id + ".jpg", "obj_index": str(index),
            "label": label, "class_id": "0" if label == "Reflective" else "1",
            "kind": "polygon", "n_points": "4", "img_w": str(w), "img_h": str(h),
            "x_min": str(x0), "y_min": str(y0), "x_max": str(x1), "y_max": str(y1),
            "box_w": str(x1 - x0), "box_h": str(y1 - y0), "area_ratio": "0.01", "fill_ratio": "1.0"}


def images(*ids):
    return [{"image_id": i, "image_name": i + ".jpg"} for i in ids]


def corr(image_id, action, expect_label, box, new_label="", idx="0"):
    return {"image_id": image_id, "obj_index": idx, "action": action, "expect_label": expect_label,
            "expect_box": box, "new_label": new_label, "reason": "test", "decided_by": "t",
            "decided_on": "2026-01-01"}


def run(objects, imgs, corrections=(), exclusions=(), tol=1.5, redundant=0.9):
    return curate(objects, imgs, list(corrections), list(exclusions), CLASS_NAMES, tol, redundant)


def kept(result):
    return [o for o in result["objects"] if o["status"] == "kept"]


def test_relabel_matches_by_box_not_by_index_and_updates_class_id():
    objects = [obj("i1", 0, "Reflective", (500, 500, 600, 600)),
               obj("i1", 1, "Non-Reflective", (10, 10, 50, 50))]
    corrections = [corr("i1", "relabel", "Non-Reflective", "10;10;50;50", "Reflective", idx="7")]  # wrong index on purpose
    result = run(objects, images("i1"), corrections)
    assert result["problems"] == []
    fixed = [o for o in kept(result) if o["obj_index"] == "1"][0]
    assert fixed["label"] == "Reflective" and fixed["class_id"] == "0"
    assert fixed["label_original"] == "Non-Reflective"
    assert [e["action"] for e in result["log"]] == ["relabel"]


def test_relabel_already_fixed_in_source_is_not_an_error():
    objects = [obj("i1", 0, "Reflective", (10, 10, 50, 50))]
    result = run(objects, images("i1"), [corr("i1", "relabel", "Non-Reflective", "10;10;50;50", "Reflective")])
    assert result["problems"] == []
    assert [e["action"] for e in result["log"]] == ["correction_already_in_source"]


def test_correction_that_matches_nothing_is_a_problem():
    objects = [obj("i1", 0, "Non-Reflective", (10, 10, 50, 50))]
    result = run(objects, images("i1"), [corr("i1", "relabel", "Non-Reflective", "300;300;400;400", "Reflective")])
    assert len(result["problems"]) == 1 and "expected exactly 1" in result["problems"][0]


def test_unknown_image_and_bad_values_are_problems():
    objects = [obj("i1", 0, "Reflective", (10, 10, 50, 50))]
    assert run(objects, images("i1"), [corr("zzz", "drop", "Reflective", "10;10;50;50")])["problems"]
    assert run(objects, images("i1"), [corr("i1", "relabel", "Reflective", "10;10;50;50", "Banana")])["problems"]
    assert run(objects, images("i1"), [corr("i1", "erase", "Reflective", "10;10;50;50")])["problems"]
    assert run(objects, images("i1"), [corr("i1", "drop", "Reflective", "1;2;3")])["problems"]


def test_drop_correction_removes_only_the_named_object():
    objects = [obj("i1", 0, "Reflective", (10, 10, 50, 50)), obj("i1", 1, "Reflective", (300, 300, 400, 400))]
    result = run(objects, images("i1"), [corr("i1", "drop", "Reflective", "300;300;400;400", idx="1")])
    assert result["problems"] == []
    assert [o["obj_index"] for o in kept(result)] == ["0"]
    assert [o["status"] for o in result["objects"]][1] == "dropped_correction"


def test_redundant_objects_keep_the_first_one():
    box = (100, 100, 200, 200)
    objects = [obj("i1", 0, "Reflective", box), obj("i1", 1, "Reflective", (101, 101, 201, 201)),
               obj("i1", 2, "Reflective", (100, 101, 200, 201))]
    result = run(objects, images("i1"))
    assert [o["obj_index"] for o in kept(result)] == ["0"]
    assert [e["action"] for e in result["log"]] == ["drop_redundant", "drop_redundant"]


def test_redundant_rule_ignores_other_class_and_low_overlap():
    objects = [obj("i1", 0, "Reflective", (100, 100, 200, 200)),
               obj("i1", 1, "Non-Reflective", (100, 100, 200, 200)),    # same place, other class
               obj("i1", 2, "Reflective", (150, 100, 250, 200))]        # IoU about 0.33
    assert len(kept(run(objects, images("i1")))) == 3


def test_redundant_rule_works_per_image():
    objects = [obj("i1", 0, "Reflective", (100, 100, 200, 200)),
               obj("i2", 0, "Reflective", (100, 100, 200, 200))]
    assert len(kept(run(objects, images("i1", "i2")))) == 2


def test_exclusion_removes_objects_and_marks_the_image():
    objects = [obj("i1", 0, "Reflective", (10, 10, 50, 50)), obj("i2", 0, "Reflective", (10, 10, 50, 50))]
    result = run(objects, images("i1", "i2"), exclusions=[{"image_id": "i2", "reason": "incomplete labels"}])
    assert result["problems"] == []
    assert [o["image_id"] for o in kept(result)] == ["i1"]
    by_id = {i["image_id"]: i for i in result["images"]}
    assert by_id["i2"]["included"] is False and by_id["i2"]["exclusion_reason"] == "incomplete labels"
    assert by_id["i1"]["included"] is True and by_id["i1"]["n_objects_kept"] == 1


def test_exclusion_of_unknown_image_is_a_problem():
    result = run([obj("i1", 0, "Reflective", (10, 10, 50, 50))], images("i1"),
                 exclusions=[{"image_id": "nope", "reason": "x"}])
    assert result["problems"]


def test_relabelled_object_in_an_excluded_image_is_still_logged_then_excluded():
    objects = [obj("i1", 0, "Reflective", (10, 10, 50, 50))]
    result = run(objects, images("i1"),
                 corrections=[corr("i1", "relabel", "Reflective", "10;10;50;50", "Non-Reflective")],
                 exclusions=[{"image_id": "i1", "reason": "partial"}])
    assert result["problems"] == [] and kept(result) == []
    assert [e["action"] for e in result["log"]] == ["relabel", "exclude_image"]