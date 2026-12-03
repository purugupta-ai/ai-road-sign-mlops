from src.validation.bias_checks import (
    area_bin, classify_family, compile_families, shortcut_baseline, size_bucket,
)

FAMILIES = compile_families([
    {"name": "whatsapp", "regex": r"^IMG-\d{8}-WA\d+"},
    {"name": "img_camera", "regex": r"^IMG_\d+"},
    {"name": "converted", "regex": r"(?i)_png|_jpe?g"},
    {"name": "digits_only", "regex": r"(?i)^\d+\.(jpg|jpeg|png)$"},
    {"name": "d_digits", "regex": r"(?i)^d\d+\."},
])


def test_family_classification():
    assert classify_family("IMG-20250906-WA0530.jpg", FAMILIES) == "whatsapp"
    assert classify_family("9490.jpg", FAMILIES) == "digits_only"
    assert classify_family("D1730.JPG", FAMILIES) == "d_digits"
    assert classify_family("something_else.jpg", FAMILIES) == "other"


def test_first_matching_family_wins():
    # matches both img_camera and converted; img_camera comes first
    assert classify_family("IMG_5759_JPG.jpg", FAMILIES) == "img_camera"
    assert classify_family("40_png.jpg", FAMILIES) == "converted"


def test_size_bucket():
    edges = [0.2, 1.0]
    assert size_bucket(640, 640, 640, edges) == "exactly_640x640"
    assert size_bucket(100, 100, 640, edges) == "<0.2MP"
    assert size_bucket(1000, 500, 640, edges) == "0.2-1MP"
    assert size_bucket(2000, 1000, 640, edges) == ">=1MP"


def test_area_bin():
    edges = [0.02, 0.10, 0.30]
    assert area_bin(0.01, edges) == "<0.02"
    assert area_bin(0.05, edges) == "0.02-0.1"
    assert area_bin(0.20, edges) == "0.1-0.3"
    assert area_bin(0.50, edges) == ">=0.3"


def test_shortcut_baseline_perfectly_separable_feature():
    items = [("a", "Reflective")] * 3 + [("b", "Non-Reflective")] * 2
    result = shortcut_baseline(items)
    assert result["accuracy"] == 1.0 and result["balanced_accuracy"] == 1.0
    assert result["n_cells"] == 2


def test_shortcut_baseline_feature_with_no_information():
    items = [("a", "Reflective")] * 3 + [("a", "Non-Reflective")] * 2
    result = shortcut_baseline(items)
    assert result["accuracy"] == 0.6
    assert result["balanced_accuracy"] == 0.5
    assert result["recall_per_class"] == {"Non-Reflective": 0.0, "Reflective": 1.0}


def test_shortcut_baseline_is_deterministic_on_ties():
    items = [("a", "Reflective"), ("a", "Non-Reflective")]
    assert shortcut_baseline(items) == shortcut_baseline(list(reversed(items)))