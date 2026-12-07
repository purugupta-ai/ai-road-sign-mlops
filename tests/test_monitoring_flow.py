import json

import pytest

from src.monitoring import decision as dec
from src.monitoring import reference
from src.monitoring import run as monitoring
from src.orchestration import monitoring_flow as mf


def pending_decision(tmp_path):
    cfg = monitoring.load_config()
    cfg["reference"]["out_dir"] = str(tmp_path)
    d = dec.decide({"status": "alert", "share_drifted": 0.5, "drifted": ["empty"]}, cfg, 0, None)
    return dec.save(d, cfg)


def test_nobody_answering_leaves_the_recommendation_pending(tmp_path):
    path = pending_decision(tmp_path)
    assert mf.handle_answer(str(path), None, True, lambda: pytest.fail("must not retrain")) == {"status": "pending_approval", "retraining": None}
    assert json.loads(path.read_text())["status"] == "pending_approval"


def test_an_approval_starts_retraining_and_a_rejection_does_not(tmp_path):
    path = pending_decision(tmp_path)
    started = []
    out = mf.handle_answer(str(path), mf.RetrainApproval(approve=True, by="puru"), True, lambda: started.append(1) or {"tag": "full_x"})
    assert out == {"status": "approved", "retraining": {"tag": "full_x"}} and started == [1]
    assert json.loads(path.read_text())["decided_by"] == "puru"
    other = pending_decision(tmp_path / "again")
    assert mf.handle_answer(str(other), mf.RetrainApproval(approve=False, by="puru"), True, lambda: pytest.fail("must not retrain"))["status"] == "rejected"


def test_approval_without_start_retraining_only_records_the_decision(tmp_path):
    path = pending_decision(tmp_path)
    assert mf.handle_answer(str(path), mf.RetrainApproval(approve=True, by="x"), False, lambda: pytest.fail("no"))["retraining"] is None


def test_the_flow_checks_publishes_and_waits_for_an_answer(tmp_path, monkeypatch):
    path = pending_decision(tmp_path)
    cfg = monitoring.load_config()
    drift = {"status": "alert", "drifted": ["empty"], "share_drifted": 0.5}
    decision = {"recommend_retrain": True, "reasons": ["drift"]}
    built, published, asked = [], [], []
    monkeypatch.setattr(monitoring, "production_card", lambda: ({"model_id": "m"}, 2))
    monkeypatch.setattr(monitoring, "load_config", lambda: cfg)
    monkeypatch.setattr(reference, "load", lambda c: (None, {"version": 1}))             # reference belongs to an older version
    monkeypatch.setattr(reference, "build", lambda card, version, c: built.append(version))
    monkeypatch.setattr(monitoring, "check", lambda c, card: {"drift": drift, "decision": decision, "decision_path": str(path), "report": "r.md"})
    monkeypatch.setattr(mf.reports, "publish", lambda *a, **k: published.append(a[1]))
    monkeypatch.setattr(mf, "ask_approval", lambda d, hours: asked.append(hours) or mf.RetrainApproval(approve=False, by="puru"))
    out = mf.monitoring_flow(approval_hours=5)
    assert built == [2] and published == ["monitoring"] and asked == [5]
    assert out["answer"]["status"] == "rejected" and out["status"] == "alert"


def test_a_quiet_check_asks_nobody(tmp_path, monkeypatch):
    monkeypatch.setattr(monitoring, "production_card", lambda: ({}, 1))
    monkeypatch.setattr(reference, "load", lambda c: (None, {"version": 1}))
    monkeypatch.setattr(monitoring, "check", lambda c, card: {"drift": {"status": "ok", "drifted": [], "share_drifted": 0}, "decision": {"recommend_retrain": False, "reasons": []},
                                                              "decision_path": None, "report": "r.md"})
    monkeypatch.setattr(mf.reports, "publish", lambda *a, **k: True)
    monkeypatch.setattr(mf, "ask_approval", lambda *a: pytest.fail("nobody should be asked"))
    assert mf.monitoring_flow()["answer"] is None
