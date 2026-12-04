from src.validation.review_candidates import build_candidates


def finding(kind, a="A1", b="B1", obj_a="0", obj_b=""):
    return {"kind": kind, "image_id_a": a, "name_a": a + ".jpg", "obj_a": obj_a,
            "image_id_b": b, "name_b": b + ".jpg", "obj_b": obj_b}


def test_both_images_of_a_finding_are_listed_once_each():
    rows = build_candidates([finding("unmatched_in_b")])
    assert [r["image_id"] for r in rows] == ["A1", "B1"]
    assert rows[0]["partner_image_ids"] == "B1" and rows[1]["partner_image_ids"] == "A1"


def test_findings_are_counted_per_image_and_partners_merged():
    rows = build_candidates([finding("unmatched_in_b", obj_a="0"),
                             finding("unmatched_in_b", obj_a="1"),
                             finding("class_conflict", a="A1", b="C1", obj_a="2", obj_b="0")])
    first = {r["image_id"]: r for r in rows}["A1"]
    assert first["n_findings"] == 3
    assert first["kinds"] == "class_conflict=1;unmatched_in_b=2"
    assert first["partner_image_ids"] == "B1;C1"


def test_no_findings_gives_an_empty_list():
    assert build_candidates([]) == []


def test_rows_are_sorted_by_image_id():
    rows = build_candidates([finding("unmatched_in_a", a="Z9", b="B2")])
    assert [r["image_id"] for r in rows] == ["B2", "Z9"]