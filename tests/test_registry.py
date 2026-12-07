import json
from pathlib import Path

import pytest

from src.evaluation.predictions import ModelSpec
from src.registry import gates, register, store

CFG = {"gates": {"min_recall": 0.6, "min_precision": 0.7, "min_f1": 0.7, "max_recall_std": 0.12, "max_test_drop": 0.15, "require_test": False},
       "promotion": {"auto_first": True, "margin": 0.02, "tie_prefers": "arch1"},
       "models": {"arch1": "m-arch1", "arch2": "m-arch2", "legacy_single": "m-leg1", "legacy_two_stage": "m-leg2"},
       "experiment": "registry_test"}


def ms(mean, std=0.01):
    return {"mean": mean, "std": std}


def summary(recall=0.7, precision=0.8, f1=0.75, std=0.03):
    return {"recall": ms(recall, std), "precision": ms(precision), "f1": ms(f1), "ap50": ms(0.7)}


# ----------------------------------------------------------------------------- gates
def test_a_good_model_passes_and_each_weak_point_fails_its_own_gate():
    ok = gates.evaluate_gates(summary(), summary(recall=0.65), 3, 3, True, CFG)
    assert gates.passed(ok)
    names = lambda r: [g["name"] for g in r if not g["ok"]]                                      # noqa: E731
    assert names(gates.evaluate_gates(summary(recall=0.5), None, 3, 3, True, CFG)) == ["validation recall"]
    assert names(gates.evaluate_gates(summary(precision=0.6), None, 3, 3, True, CFG)) == ["validation precision"]
    assert names(gates.evaluate_gates(summary(f1=0.6), None, 3, 3, True, CFG)) == ["validation F1"]
    assert names(gates.evaluate_gates(summary(std=0.2), None, 3, 3, True, CFG)) == ["seeds agree (recall std)"]
    assert names(gates.evaluate_gates(summary(), None, 2, 3, True, CFG)) == ["all seeds trained and evaluated"]
    assert names(gates.evaluate_gates(summary(), None, 3, 3, False, CFG)) == ["evaluated weights are the registered weights"]
    assert names(gates.evaluate_gates(summary(recall=0.8), summary(recall=0.5), 3, 3, True, CFG)) == ["test recall confirms validation"]


def test_a_missing_test_score_only_blocks_when_required():
    strict = {**CFG, "gates": {**CFG["gates"], "require_test": True}}
    assert gates.passed(gates.evaluate_gates(summary(), None, 3, 3, True, CFG))
    assert not gates.passed(gates.evaluate_gates(summary(), None, 3, 3, True, strict))


def test_best_seed_has_the_best_validation_f1():
    def score(tp, n, pred):
        return {"metrics": {"positive": {"tp": tp, "objects": n, "predicted": pred}}}
    assert gates.best_seed({"a_42": score(40, 58, 50), "a_43": score(45, 58, 50), "a_44": score(30, 58, 50)}) == "a_43"


def cand(f1, ok=True):
    return {"passed": ok, "f1": f1}


def test_decisions_first_promotion_tie_replacement_and_failure():
    boot_tie = {"low": -0.02, "high": 0.08}
    boot_clear = {"low": 0.03, "high": 0.1}
    nothing = gates.decide({"arch1": cand(0.5, False), "arch2": cand(0.5, False)}, None, None, CFG, False)
    assert nothing["register"] == [] and nothing["production"] is None
    tie = gates.decide({"arch1": cand(0.74), "arch2": cand(0.78)}, None, boot_tie, CFG, False)      # arch2 ahead but not provably: arch1 leads
    assert tie["production"] == "arch1" and tie["challenger"] == ["arch2"]
    clear = gates.decide({"arch1": cand(0.74), "arch2": cand(0.80)}, None, {"low": -0.1, "high": -0.02}, CFG, False)
    assert clear["production"] == "arch2"
    only = gates.decide({"arch1": cand(0.5, False), "arch2": cand(0.8)}, None, boot_clear, CFG, False)
    assert only["register"] == ["arch2"] and only["production"] == "arch2"
    current = {"arch": "arch1", "f1": 0.75}
    kept = gates.decide({"arch1": cand(0.76), "arch2": cand(0.76)}, current, boot_tie, CFG, True)       # gain 0.01 < margin
    assert kept["production"] is None and kept["pending"] is None and set(kept["challenger"]) == {"arch1", "arch2"}
    waiting = gates.decide({"arch1": cand(0.80), "arch2": cand(0.70)}, current, boot_clear, CFG, False)
    assert waiting["production"] is None and waiting["pending"] == "arch1"
    approved = gates.decide({"arch1": cand(0.80), "arch2": cand(0.70)}, current, boot_clear, CFG, True)
    assert approved["production"] == "arch1" and approved["pending"] is None
    manual_first = {**CFG, "promotion": {**CFG["promotion"], "auto_first": False}}
    assert gates.decide({"arch1": cand(0.8)}, None, None, manual_first, False)["pending"] == "arch1"


# ----------------------------------------------------------------------------- MLflow side
@pytest.fixture
def world(tmp_path, monkeypatch):
    files = {}
    for name in ("d1.pt", "d2.pt", "c2.pt"):
        (tmp_path / name).write_bytes(name.encode())
        files[name] = tmp_path / name
    (tmp_path / "classifier.json").write_text(json.dumps({"image_size": 224}), encoding="utf-8")
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    (tmp_path / "report.md").write_text("x", encoding="utf-8")

    def metrics(tp):
        return {"metrics": {"positive": {"tp": tp, "objects": 58, "predicted": 55, "recall": tp / 58, "precision": tp / 55, "ap50": 0.7}}}
    groups = {"1": [ModelSpec("arch1_seed42", "arch1", {"detector": str(files["d1.pt"])})],
              "2": [ModelSpec("arch2_seed42", "arch2", {"detector": str(files["d2.pt"]), "classifier": str(files["c2.pt"])})]}
    report = {"tag": "full_x", "seeds": [42], "positive_class": "Non-Reflective", "thresholds": {"arch1_seed42": {"conf": 0.6}, "arch2_seed42": {"conf": 0.7}},
              "val": {"summary": {"1": summary(0.72, 0.85, 0.78), "2": summary(0.68, 0.83, 0.74)},
                      "scores": {"arch1_seed42": {"group": "1", **metrics(44)}, "arch2_seed42": {"group": "2", **metrics(40)}},
                      "bootstrap": {"f1": {"low": -0.02, "high": 0.08}}},
              "test": {"summary": {"1": summary(0.7), "2": summary(0.65)}}}
    ev = {"cfg": {"class_names": {0: "Reflective", 1: "Non-Reflective"}, "processing": {"crop_margin": 0.1, "min_crop_side_px": 24}},
          "mcfg": {"evaluation": {"min_conf": 0.05, "max_det": 50, "iou": 0.5}, "detector": {"imgsz": 640}, "classifier": {"image_size": 224}},
          "rcfg": CFG, "report": report, "report_path": tmp_path / "report.json", "groups": groups, "dataset": {"fingerprint": "abc123"}}
    monkeypatch.setattr(register.predictions, "load_cache", lambda *a, **k: {"ok": True})
    client = store.client_for("sqlite:///" + (tmp_path / "mlflow.db").as_posix())
    experiment_id = client.create_experiment("reg", artifact_location=(tmp_path / "art").as_uri())
    return ev, client, experiment_id, tmp_path


def run_once(ev, client, experiment_id, approve=False):
    assessed = register.assess(ev)
    current = store.current_production(client, {"arch1": CFG["models"]["arch1"], "arch2": CFG["models"]["arch2"]})
    plan = gates.decide({a: {"passed": i["passed"], "f1": i["f1"]} for a, i in assessed.items()}, current,
                        ev["report"]["val"]["bootstrap"]["f1"], CFG, approve)
    return assessed, plan, register.apply(client, experiment_id, ev, assessed, plan)


def test_registering_creates_versions_aliases_and_a_readable_model_card(world):
    ev, client, exp, tmp = world
    assessed, plan, versions = run_once(ev, client, exp)
    assert assessed["arch1"]["passed"] and assessed["arch2"]["passed"]
    assert versions == {"arch1": 1, "arch2": 1}
    assert plan["production"] == "arch1"                                                       # tie: the simpler architecture
    assert store.aliases_of(client, "m-arch1") == {"production": 1}
    assert store.aliases_of(client, "m-arch2") == {"challenger": 1}
    import mlflow
    folder = Path(mlflow.artifacts.download_artifacts(artifact_uri=client.get_model_version("m-arch2", "1").source, dst_path=str(tmp / "dl")))
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    assert card["operating_confidence"] == 0.7 and card["classifier"]["image_size"] == 224
    assert set(card["files"]) == {"detector.pt", "classifier.pt", "classifier.json"} and card["dataset"]["fingerprint"] == "abc123"
    assert (folder / "classifier.pt").read_bytes() == b"c2.pt"


def test_running_again_with_the_same_weights_does_not_create_duplicates(world):
    ev, client, exp, _ = world
    run_once(ev, client, exp)
    _, _, versions = run_once(ev, client, exp)
    assert versions == {"arch1": 1, "arch2": 1}
    assert len(client.search_model_versions("name='m-arch1'")) == 1


def test_a_better_model_waits_for_approval_and_then_replaces_production_everywhere(world):
    ev, client, exp, tmp = world
    run_once(ev, client, exp)
    (tmp / "d2.pt").write_bytes(b"new detector")                                                # a retrained architecture 2
    ev["report"]["val"]["summary"]["2"] = summary(0.8, 0.9, 0.85)
    ev["report"]["val"]["scores"]["arch2_seed42"]["metrics"]["positive"].update(tp=50, predicted=52)
    ev["report"]["val"]["bootstrap"]["f1"] = {"low": -0.2, "high": -0.05}                      # arch2 clearly ahead
    _, plan, _ = run_once(ev, client, exp, approve=False)
    assert plan["pending"] == "arch2" and store.aliases_of(client, "m-arch1") == {"production": 1}
    assert store.aliases_of(client, "m-arch2")["pending-approval"] == 2
    _, plan, _ = run_once(ev, client, exp, approve=True)
    assert plan["production"] == "arch2"
    assert "production" not in store.aliases_of(client, "m-arch1")
    assert store.aliases_of(client, "m-arch2")["production"] == 2
    assert store.current_production(client, {"arch1": "m-arch1", "arch2": "m-arch2"})["arch"] == "arch2"


def test_a_failing_architecture_is_not_registered(world):
    ev, client, exp, _ = world
    ev["report"]["val"]["summary"]["2"] = summary(recall=0.3, f1=0.4)
    assessed, plan, versions = run_once(ev, client, exp)
    assert not assessed["arch2"]["passed"] and "arch2" not in versions and plan["production"] == "arch1"
    assert client.search_model_versions("name='m-arch2'") == []


def test_markdown_report_lists_gates_and_the_decision(world):
    ev, client, exp, _ = world
    assessed, plan, versions = run_once(ev, client, exp)
    text = register.report_markdown("full_x", assessed, plan, versions, {}, None, False)
    assert "## arch1: PASSED the gates" in text and "## Decision" in text and "validation recall" in text
