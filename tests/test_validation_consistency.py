from src.validation.label_consistency import compare_pair


def row(label, box, w=100, h=100, idx=0):
    x0, y0, x1, y1 = box
    return {"obj_index": str(idx), "label": label, "img_w": str(w), "img_h": str(h),
            "x_min": str(x0), "y_min": str(y0), "x_max": str(x1), "y_max": str(y1)}


def kinds(found):
    return sorted(f["kind"] for f in found)


def test_identical_copies_have_no_findings():
    a = [row("Reflective", (10, 10, 30, 30))]
    b = [row("Reflective", (11, 10, 31, 30))]
    assert compare_pair(a, b, "identity", 0.5) == []


def test_class_conflict_on_the_same_sign():
    a = [row("Reflective", (10, 10, 30, 30))]
    b = [row("Non-Reflective", (10, 10, 30, 30))]
    assert kinds(compare_pair(a, b, "identity", 0.5)) == ["class_conflict"]


def test_a_sign_labelled_in_only_one_copy_is_reported_on_the_right_side():
    a = [row("Reflective", (10, 10, 30, 30)), row("Reflective", (60, 60, 90, 90), idx=1)]
    b = [row("Reflective", (10, 10, 30, 30))]
    found = compare_pair(a, b, "identity", 0.5)
    assert kinds(found) == ["unmatched_in_b"] and found[0]["a"]["obj_index"] == "1"
    found_reverse = compare_pair(b, a, "identity", 0.5)
    assert kinds(found_reverse) == ["unmatched_in_a"]


def test_flipped_copy_matches_only_with_the_right_variant():
    a = [row("Reflective", (10, 10, 30, 30))]
    b = [row("Reflective", (70, 10, 90, 30))]          # mirrored left-right
    assert compare_pair(a, b, "hflip", 0.5) == []
    assert kinds(compare_pair(a, b, "identity", 0.5)) == ["unmatched_in_a", "unmatched_in_b"]


def test_vertical_flip_and_rotation_by_180():
    a = [row("Reflective", (10, 10, 30, 30))]
    assert compare_pair(a, [row("Reflective", (10, 70, 30, 90))], "vflip", 0.5) == []
    assert compare_pair(a, [row("Reflective", (70, 70, 90, 90))], "rot180", 0.5) == []


def test_different_image_sizes_are_compared_by_relative_position():
    a = [row("Reflective", (10, 10, 30, 30), w=100, h=100)]
    b = [row("Reflective", (20, 20, 60, 60), w=200, h=200)]
    assert compare_pair(a, b, "identity", 0.5) == []


def test_each_object_is_matched_at_most_once():
    a = [row("Reflective", (10, 10, 30, 30)), row("Non-Reflective", (11, 10, 31, 30), idx=1)]
    b = [row("Reflective", (10, 10, 30, 30))]
    assert kinds(compare_pair(a, b, "identity", 0.5)) == ["unmatched_in_b"]


def test_two_empty_copies_are_consistent():
    assert compare_pair([], [], "identity", 0.5) == []