import pytest

from src.validation.geometry import (
    box_overshoot, clip_box, cxcywh_to_xyxy, iou, polygon_area, polygon_bbox,
    to_float_points, upright_size,
)


def test_polygon_bbox_matches_real_example():
    # points from the first real image (99 x 104) seen in Phase 0
    pts = [(10, 20), (10.084, 25.086), (37.63, 84.851), (42.303, 93.213), (44, 95), (47, 95),
           (84.475, 29.287), (90.85, 16.736), (89.057, 13.349), (15, 17)]
    box = polygon_bbox(pts)
    assert box == pytest.approx((10, 13.349, 90.85, 95))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert cx == pytest.approx(50.4252, abs=0.01)    # Roboflow's own x
    assert cy == pytest.approx(54.1743, abs=0.01)    # Roboflow's own y


def test_polygon_area_square_and_triangle():
    assert polygon_area([(0, 0), (10, 0), (10, 10), (0, 10)]) == pytest.approx(100)
    assert polygon_area([(0, 0), (10, 0), (0, 10)]) == pytest.approx(50)


def test_polygon_area_collinear_is_zero():
    assert polygon_area([(0, 0), (5, 5), (10, 10)]) == pytest.approx(0)


def test_iou_cases():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_centre_box_conversion():
    assert cxcywh_to_xyxy(50, 50, 20, 10) == (40, 45, 60, 55)


def test_overshoot_and_clip():
    assert box_overshoot((-3, 0, 10, 10), 20, 20) == pytest.approx(3)
    assert box_overshoot((0, 0, 25, 10), 20, 20) == pytest.approx(5)
    assert box_overshoot((1, 1, 10, 10), 20, 20) == 0
    assert clip_box((-3, 0, 25, 10), 20, 20) == (0, 0, 20, 10)


def test_upright_size_swaps_only_for_orientation_5_to_8():
    assert upright_size(4000, 3000, 6) == (3000, 4000)
    assert upright_size(4000, 3000, 8) == (3000, 4000)
    assert upright_size(4000, 3000, 1) == (4000, 3000)
    assert upright_size(4000, 3000, 3) == (4000, 3000)
    assert upright_size(4000, 3000, 0) == (4000, 3000)
    assert upright_size(4000, 3000, None) == (4000, 3000)


def test_to_float_points_accepts_numeric_strings_and_rejects_garbage():
    assert to_float_points([["1", "2"], [3, 4]]) == [(1.0, 2.0), (3.0, 4.0)]
    assert to_float_points([[1, "x"]]) is None
    assert to_float_points([[1]]) is None
    assert to_float_points([[float("nan"), 1]]) is None