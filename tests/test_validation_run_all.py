from src.validation.run_all import build_stages, run_pipeline


def make_stage(calls, name, code=0, boom=False):
    def func():
        calls.append(name)
        if boom:
            raise RuntimeError("something broke")
        return code
    return name, func


def test_all_stages_pass_returns_zero_and_runs_in_order():
    calls = []
    overall, results = run_pipeline([make_stage(calls, "a"), make_stage(calls, "b"), make_stage(calls, "c")])
    assert overall == 0 and calls == ["a", "b", "c"]
    assert [r["stage"] for r in results] == ["a", "b", "c"]


def test_pipeline_stops_at_the_first_failing_stage():
    calls = []
    overall, results = run_pipeline([make_stage(calls, "a"), make_stage(calls, "b", code=1),
                                     make_stage(calls, "c")])
    assert overall == 1 and calls == ["a", "b"]
    assert [r["exit_code"] for r in results] == [0, 1]


def test_an_exception_counts_as_a_failure_and_stops_the_pipeline():
    calls = []
    overall, results = run_pipeline([make_stage(calls, "a", boom=True), make_stage(calls, "b")])
    assert overall == 1 and calls == ["a"]
    assert "RuntimeError" in results[0]["error"]


def test_stage_order_has_prerequisites_first():
    names = [name for name, _ in build_stages("configs/data_config.yaml")]
    assert names == ["validate", "near_duplicates", "curate", "label_consistency",
                     "review_candidates", "letterbox", "bias_checks"]
    assert names.index("near_duplicates") < names.index("label_consistency")
    assert names.index("curate") < names.index("label_consistency") < names.index("review_candidates")


def test_overlays_are_optional_and_come_last():
    assert "overlays" not in [n for n, _ in build_stages("c.yaml")]
    assert [n for n, _ in build_stages("c.yaml", overlays=True)][-1] == "overlays"