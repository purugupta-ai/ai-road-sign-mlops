"""Offline unit tests for the pure helper functions of the ingestion stage."""
from src.ingestion.roboflow_ingest import (
    extension_mismatch,
    plan_filenames,
    safe_filename,
    summarise_annotation,
)


def test_safe_filename_replaces_illegal_characters():
    assert safe_filename("a<b>:c?.jpg") == "a_b__c_.jpg"


def test_safe_filename_strips_trailing_dots_and_spaces():
    assert safe_filename("photo. ") == "photo"


def test_safe_filename_avoids_reserved_names():
    assert safe_filename("CON.jpg") == "_CON.jpg"


def test_plan_filenames_keeps_unique_names_unchanged():
    assert plan_filenames([{"id": "x", "name": "a.jpg"}]) == {"x": "a.jpg"}


def test_plan_filenames_handles_case_insensitive_collisions():
    records = [
        {"id": "a1", "name": "Img.JPG"},
        {"id": "b2", "name": "img.jpg"},
        {"id": "c3", "name": "other.jpg"},
    ]
    plan = plan_filenames(records)
    assert plan["a1"] == "Img__a1.JPG"
    assert plan["b2"] == "img__b2.jpg"
    assert plan["c3"] == "other.jpg"


def test_extension_mismatch():
    assert extension_mismatch("x.png", "JPEG") is True
    assert extension_mismatch("x.jpeg", "JPEG") is False
    assert extension_mismatch("x.jpg", "MPO") is False
    assert extension_mismatch("x.png", None) is False


def test_summarise_annotation_counts_objects_and_labels():
    image = {"annotation": {"width": 100, "height": 50, "boxes": [
        {"type": "polygon", "label": "Reflective"},
        {"type": "polygon", "label": "Non-Reflective"},
        {"type": "polygon", "label": "Reflective"},
    ]}}
    s = summarise_annotation(image)
    assert s["n_objects"] == 3
    assert s["label_counts"] == {"Non-Reflective": 1, "Reflective": 2}
    assert s["object_types"] == {"polygon": 3}
    assert s["api_width"] == 100 and s["api_height"] == 50


def test_summarise_annotation_missing_annotation():
    s = summarise_annotation({})
    assert s["has_annotation"] is False
    assert s["n_objects"] == 0