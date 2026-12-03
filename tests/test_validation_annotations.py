from src.validation.annotations import check_duplicate_objects, parse_image
from src.validation.issues import CRITICAL, WARNING, IssueLog

SQUARE = [[10, 10], [50, 10], [50, 50], [10, 50]]     # 40 x 40 square, centre (30, 30)


def make_image(boxes, width=100, height=100, name="a.jpg"):
    return {"id": "img1", "name": name,
            "annotation": {"width": width, "height": height, "boxes": boxes}}


def polygon(points=SQUARE, label="Reflective", x="30", y="30", w="40", h="40"):
    return {"id": "1", "type": "polygon", "label": label, "points": points,
            "x": x, "y": y, "width": w, "height": h}


def run(boxes, vcfg, class_ids, **kwargs):
    log = IssueLog()
    objs = parse_image(make_image(boxes, **kwargs), class_ids, vcfg, log)
    return objs, log


def severities(log, check):
    return {i.severity for i in log.items if i.check == check}


def test_good_polygon_has_no_issues(vcfg, class_ids):
    objs, log = run([polygon()], vcfg, class_ids)
    assert len(objs) == 1 and log.items == []
    o = objs[0]
    assert o.kind == "polygon" and o.class_id == 0
    assert o.box == (10, 10, 50, 50)
    assert o.fill_ratio == 1.0
    assert o.api_box_max_diff < 0.05


def test_class_ids_follow_config(vcfg, class_ids):
    objs, _ = run([polygon(label="Non-Reflective")], vcfg, class_ids)
    assert objs[0].class_id == 1


def test_api_box_mismatch_is_a_warning(vcfg, class_ids):
    objs, log = run([polygon(x="35")], vcfg, class_ids)
    assert len(objs) == 1
    assert severities(log, "api_box_mismatch") == {WARNING}


def test_unknown_class_is_critical_and_object_is_not_used(vcfg, class_ids):
    objs, log = run([polygon(label="Sign")], vcfg, class_ids)
    assert objs == [] and severities(log, "unknown_class") == {CRITICAL}


def test_polygon_with_too_few_points(vcfg, class_ids):
    objs, log = run([polygon(points=[[1, 1], [5, 5]])], vcfg, class_ids)
    assert objs == [] and severities(log, "polygon_too_few_points") == {CRITICAL}


def test_zero_area_polygon(vcfg, class_ids):
    objs, log = run([polygon(points=[[0, 0], [5, 5], [10, 10]])], vcfg, class_ids)
    assert objs == [] and severities(log, "polygon_zero_area") == {CRITICAL}


def test_malformed_polygon(vcfg, class_ids):
    objs, log = run([polygon(points=[[1, "a"], [2, 2], [3, 1]])], vcfg, class_ids)
    assert objs == [] and severities(log, "malformed_polygon") == {CRITICAL}


def test_small_overshoot_is_warned_and_clipped(vcfg, class_ids):
    pts = [[60, 10], [105, 10], [105, 50], [60, 50]]       # sticks out 5 px to the right
    objs, log = run([polygon(points=pts, x="82.5", y="30", w="45", h="40")], vcfg, class_ids)
    assert severities(log, "out_of_bounds") == {WARNING}
    assert objs[0].x_max == 100 and objs[0].clipped_px == 5


def test_large_overshoot_is_critical(vcfg, class_ids):
    pts = [[60, 10], [150, 10], [150, 50], [60, 50]]       # 50 px outside
    _, log = run([polygon(points=pts, x="105", y="30", w="90", h="40")], vcfg, class_ids)
    assert severities(log, "out_of_bounds") == {CRITICAL}


def test_rectangle_without_points(vcfg, class_ids):
    rect = {"id": "2", "label": "Reflective", "x": "50", "y": "50", "width": "20", "height": "20",
            "confidence": ""}
    objs, log = run([rect], vcfg, class_ids)
    assert log.items == [] and objs[0].kind == "rectangle"
    assert objs[0].box == (40, 40, 60, 60)


def test_rectangle_with_confidence_value_is_flagged(vcfg, class_ids):
    rect = {"id": "2", "label": "Reflective", "x": "50", "y": "50", "width": "20", "height": "20",
            "confidence": "0.9"}
    _, log = run([rect], vcfg, class_ids)
    assert severities(log, "object_has_confidence") == {WARNING}


def test_object_with_nothing_usable(vcfg, class_ids):
    _, log = run([{"id": "3", "label": "Reflective"}], vcfg, class_ids)
    assert severities(log, "unusable_object") == {CRITICAL}


def test_missing_annotation_and_empty_annotation(vcfg, class_ids):
    log = IssueLog()
    parse_image({"id": "x", "name": "n.jpg"}, class_ids, vcfg, log)
    assert severities(log, "no_annotation") == {WARNING}
    _, log2 = run([], vcfg, class_ids)
    assert severities(log2, "no_objects") == {WARNING}


def test_bad_annotation_size(vcfg, class_ids):
    _, log = run([polygon()], vcfg, class_ids, width=0, height=100)
    assert severities(log, "bad_annotation_size") == {CRITICAL}


def test_tiny_box_is_warned(vcfg, class_ids):
    pts = [[10, 10], [11, 10], [11, 40], [10, 40]]         # 1 px wide
    _, log = run([polygon(points=pts, x="10.5", y="25", w="1", h="30")], vcfg, class_ids)
    assert severities(log, "tiny_box") == {WARNING}


def test_duplicate_objects_same_and_different_class(vcfg, class_ids):
    objs, _ = run([polygon(), polygon()], vcfg, class_ids)
    log = IssueLog()
    check_duplicate_objects(objs, vcfg, log)
    assert severities(log, "possible_duplicate_object") == {WARNING}

    objs2, _ = run([polygon(), polygon(label="Non-Reflective")], vcfg, class_ids)
    log2 = IssueLog()
    check_duplicate_objects(objs2, vcfg, log2)
    assert severities(log2, "overlapping_different_class") == {WARNING}


def test_separate_objects_are_not_duplicates(vcfg, class_ids):
    other = [[60, 60], [90, 60], [90, 90], [60, 90]]
    objs, _ = run([polygon(), polygon(points=other, x="75", y="75", w="30", h="30")], vcfg, class_ids)
    log = IssueLog()
    check_duplicate_objects(objs, vcfg, log)
    assert log.items == []