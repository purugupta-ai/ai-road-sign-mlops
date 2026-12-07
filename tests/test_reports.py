from prefect import flow

from src.orchestration import reports


def test_artifact_keys_only_use_what_prefect_allows():
    assert reports.artifact_key("tuning", "phase8_comparison_tune960_20261206_163631_val_only") == "tuning-phase8-comparison-tune960-20261206-163631-val-only"
    assert reports.artifact_key("A b", "x__Y") == "a-b-x-y"


def test_a_missing_file_never_breaks_a_pipeline(tmp_path):
    assert reports.publish(tmp_path / "nope.md", "x") is False


def test_a_report_is_attached_to_the_flow_run(tmp_path, monkeypatch):
    seen = {}

    def fake(markdown, key, description):
        seen.update(markdown=markdown, key=key, description=description)
    import prefect.artifacts as artifacts
    monkeypatch.setattr(artifacts, "create_markdown_artifact", fake)
    report = tmp_path / "phase8_comparison_x.md"
    report.write_text("# Title\n\nrecall ±0.1\n", encoding="utf-8")

    @flow
    def run():
        return reports.publish(report, "comparison", "architecture comparison")
    assert run() is True
    assert seen["key"] == "comparison-phase8-comparison-x" and "recall ±0.1" in seen["markdown"] and str(report) in seen["markdown"]
