import json

import pytest

from src.orchestration import data_flow, pipeline_flow


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A tiny project root: the raw manifest, curation files and a state file live in tmp_path."""
    def resolve(text):
        return tmp_path / text
    monkeypatch.setattr(data_flow, "resolve", resolve)
    monkeypatch.setattr(data_flow, "load_config", lambda p="": {"paths": {"raw_dir": "raw"}, "class_names": {0: "a"}})
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "manifest.csv").write_text("id\n1\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(data_flow, "run_stage", lambda name, module, cfg: calls.append(name))
    monkeypatch.setattr(data_flow, "version_task", lambda cfg, before, after: (tmp_path / "runs").mkdir(exist_ok=True) or
                        (tmp_path / "runs" / "data_pipeline").mkdir(exist_ok=True) or
                        (tmp_path / data_flow.STATE_FILE).write_text(json.dumps({"fingerprint": after}), encoding="utf-8"))
    return tmp_path, calls


def make_outputs(root):
    for p in data_flow.KEY_OUTPUTS:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("x", encoding="utf-8")


def test_fingerprint_changes_when_the_raw_data_changes(sandbox):
    root, _ = sandbox
    first = data_flow.fingerprint()
    assert data_flow.fingerprint() == first
    (root / "raw" / "manifest.csv").write_text("id\n1\n2\n", encoding="utf-8")
    assert data_flow.fingerprint() != first


def test_first_run_does_every_stage_and_a_second_run_with_no_new_data_does_nothing(sandbox):
    root, calls = sandbox
    first = data_flow.data_flow(force=False)
    assert first["changed"] and not first["skipped"]
    assert calls == [name for name, _ in data_flow.STAGES]                  # ingest, then the five data stages
    make_outputs(root)
    calls.clear()
    second = data_flow.data_flow()
    assert second == {"changed": False, "fingerprint": first["fingerprint"], "skipped": True}
    assert calls == ["ingest"]                                              # only the cheap check of Roboflow
    calls.clear()
    assert data_flow.data_flow(skip_ingest=True)["skipped"] and calls == []
    assert not data_flow.data_flow(force=True)["skipped"]


def test_new_data_triggers_the_processing_again(sandbox):
    root, calls = sandbox
    data_flow.data_flow()
    make_outputs(root)
    (root / "raw" / "manifest.csv").write_text("id\n1\n2\n", encoding="utf-8")
    calls.clear()
    assert data_flow.data_flow()["changed"]
    assert calls[0] == "ingest" and len(calls) == len(data_flow.STAGES)


def test_a_failing_stage_stops_with_a_clear_message(monkeypatch):
    class Module:
        @staticmethod
        def parse_args(argv):
            return argv

        @staticmethod
        def run(args):
            return 1
    monkeypatch.setattr(data_flow.importlib, "import_module", lambda name: Module)
    with pytest.raises(RuntimeError, match="stage 'validate' failed"):
        data_flow.run_stage("validate", "x", "cfg")


def test_the_master_flow_runs_the_chosen_stages_in_order_and_can_stop_when_nothing_changed(monkeypatch):
    order = []
    monkeypatch.setattr(pipeline_flow, "data_flow", lambda **k: order.append("data") or {"changed": False, "fingerprint": "f", "skipped": True})
    monkeypatch.setattr(pipeline_flow, "training_flow", lambda **k: order.append(("train", k["tag"])) or "report")
    monkeypatch.setattr(pipeline_flow, "comparison_flow", lambda **k: order.append(("compare", k["tag"], k["allow_test"])) or "cmp")
    out = pipeline_flow.pipeline_flow(stages=["data", "train", "compare"], profile="smoke", only_if_data_changed=True)
    assert order == ["data"] and "training_report" not in out
    order.clear()
    out = pipeline_flow.pipeline_flow(stages=["data", "train", "compare"], profile="smoke")
    assert order[0] == "data" and order[1][0] == "train" and order[2][0] == "compare" and order[1][1] == order[2][1] == out["tag"]
    order.clear()
    pipeline_flow.pipeline_flow(stages=["compare"], allow_test=True)
    assert order == [("compare", "", True)]
    with pytest.raises(Exception, match="unknown stage"):
        pipeline_flow.pipeline_flow(stages=["deploy"])


def test_the_register_stage_runs_last_and_receives_the_approval_flag(monkeypatch):
    order = []
    monkeypatch.setattr(pipeline_flow, "comparison_flow", lambda **k: order.append("compare") or "cmp")
    monkeypatch.setattr(pipeline_flow, "registry_flow", lambda **k: order.append(("register", k["tag"], k["approve"])) or "reg")
    out = pipeline_flow.pipeline_flow(stages=["compare", "register"], approve=True)
    assert order == ["compare", ("register", "", True)] and out["registry_report"] == "reg"
