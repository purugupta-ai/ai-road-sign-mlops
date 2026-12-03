"""Shared test fixtures."""
import pytest


@pytest.fixture
def vcfg():
    """Validation thresholds used by the tests (independent of the real config file)."""
    return {
        "bounds_ok_px": 1.0, "bounds_critical_px": 20.0, "api_box_tolerance_px": 0.05,
        "min_polygon_points": 3, "min_box_side_px": 2.0, "duplicate_object_iou": 0.7,
        "large_image_megapixels": 12.0, "small_image_side_px": 100,
    }


@pytest.fixture
def class_ids():
    return {"Reflective": 0, "Non-Reflective": 1}