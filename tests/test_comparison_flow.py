import pytest

from src.orchestration import compare_flow, compare_run


def test_newest_full_run_is_found(tmp_path):
    for name in ("full_20261201_000000", "full_20261205_125817", "smoke_20261205_060618"):
        (tmp_path / name).mkdir()
    assert compare_flow.newest_full_tag(tmp_path) == "full_20261205_125817"
    assert compare_flow.newest_full_tag(tmp_path / "none") is None


def test_legacy_arguments_are_passed_through():
    args = compare_run.parse_args(["--legacy-single", "a.pt", "--legacy-stage1", "b.pt", "--legacy-stage2", "c.pt"])
    assert compare_run.legacy_argv(args) == ["--legacy-single", "a.pt", "--legacy-stage1", "b.pt", "--legacy-stage2", "c.pt"]
    assert compare_run.legacy_argv(compare_run.parse_args([])) == []


def test_the_flow_checks_first_scores_validation_and_scores_test_only_when_asked(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(compare_flow, "problems_before_starting", lambda *a: [])
    monkeypatch.setattr(compare_flow.compare, "run", lambda ns: calls.append((ns.tag, ns.allow_test, ns.force_rescore)) or 0)
    compare_flow.comparison_flow(tag="full_x")
    assert calls == [("full_x", False, False)]
    calls.clear()
    compare_flow.comparison_flow(tag="full_x", allow_test=True)
    assert calls == [("full_x", False, False), ("full_x", True, False)]


def test_missing_models_stop_the_flow_before_any_scoring(monkeypatch):
    monkeypatch.setattr(compare_flow, "problems_before_starting", lambda *a: ["architecture 1, seed 42: no trained model"])
    monkeypatch.setattr(compare_flow.compare, "run", lambda ns: pytest.fail("must not score"))
    with pytest.raises(Exception, match="Cannot start"):
        compare_flow.comparison_flow(tag="full_x")


def test_problems_are_reported_for_an_unknown_run_and_a_missing_legacy_file():
    found = compare_flow.problems_before_starting("no_such_run", [42], ["nope.pt"])
    assert found and "no outputs for run" in found[0]


def test_the_check_accepts_a_real_outputs_layout_and_names_what_is_missing(tmp_path, monkeypatch):
    from src.orchestration import pipeline as pl
    work = tmp_path / "kaggle"
    outputs = work / "full_x" / "outputs" / "outputs"                         # Kaggle returns outputs/outputs
    outputs.mkdir(parents=True)
    (outputs / "jobs_status.json").write_text("{}", encoding="utf-8")
    for seed in (42, 43):
        for name, weights in ((f"arch1_yolo26s_2class_seed{seed}", "weights/best.pt"), (f"arch2_yolo26s_1class_seed{seed}", "weights/best.pt"),
                              (f"arch2_convnext_tiny_seed{seed}", "best.pt")):
            path = outputs / "runs" / "mlruns_x" / name / weights
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"w")
    monkeypatch.setattr(pl, "load_model_config", lambda: {"orchestration": {"work_dir": str(work)}})
    monkeypatch.setattr(compare_flow, "resolve", lambda text: tmp_path / "kaggle" if text == str(work) else tmp_path / text)
    assert compare_flow.problems_before_starting("full_x", [42, 43], []) == []
    found = compare_flow.problems_before_starting("full_x", [42, 43, 44], [])
    assert len(found) == 3 and all("seed 44" in f for f in found)
    (outputs / "runs" / "mlruns_x" / "arch1_yolo26s_2class_seed42" / "weights" / "best.pt").unlink()
    assert any("weights file missing" in f for f in compare_flow.problems_before_starting("full_x", [42], []))
