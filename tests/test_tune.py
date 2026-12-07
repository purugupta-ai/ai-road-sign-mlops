from src.orchestration import pipeline as pl
from src.orchestration import tune_flow as tf
from src.orchestration import tune_run


def test_run_names_with_imgsz():
    n = pl.run_names(42, 960)
    assert n["arch1"] == "arch1_yolo26s_2class_imgsz960_seed42"
    assert n["arch2"] == "arch2_yolo26s_1class_imgsz960_seed42"
    assert n["classifier"] == "arch2_convnext_tiny_seed42"
    assert pl.run_names(42)["arch1"] == "arch1_yolo26s_2class_seed42"


def test_tune_tag_has_size():
    assert tf.tune_tag(960).startswith("tune960_")


def test_missing_base_run_reported():
    assert tf.problems_before_tuning("no_such_tag", 42)


def test_cli_defaults():
    a = tune_run.parse_args([])
    assert a.imgsz == 960 and a.seed == 42 and a.base_tag == ""
