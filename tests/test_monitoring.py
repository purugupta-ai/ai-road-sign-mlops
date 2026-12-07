import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.monitoring import decision as dec
from src.monitoring import drift, features, logs, reference, report
from src.monitoring import run as monitoring

RNG = np.random.default_rng(7)


@pytest.fixture
def mcfg(tmp_path):
    cfg = monitoring.load_config()
    cfg["logs"]["dir"] = str(tmp_path / "logs")
    cfg["reference"]["out_dir"] = str(tmp_path / "monitoring")
    cfg["reference"]["predictions_dir"] = str(tmp_path / "predictions")
    cfg["retraining"]["feedback_dir"] = str(tmp_path / "feedback")
    cfg["evidently"]["enabled"] = False
    cfg["pushgateway"]["enabled"] = False
    return cfg


def frame(n, mean_score=0.8, empty_rate=0.1, non_share=0.3, seconds=0.5, seed=0):
    rng = np.random.default_rng(seed)
    empty = rng.random(n) < empty_rate
    n_det = np.where(empty, 0, rng.integers(1, 6, n))
    return pd.DataFrame({"megapixels": rng.normal(2, 0.3, n).clip(0.1), "aspect": rng.normal(1.4, 0.1, n), "n_detections": n_det,
                         "n_reflective": n_det, "n_non_reflective": (n_det * non_share).round(),
                         "share_non_reflective": np.where(empty, np.nan, non_share + rng.normal(0, 0.05, n)),
                         "mean_score": np.where(empty, np.nan, rng.normal(mean_score, 0.08, n).clip(0.05, 1)),
                         "min_score": np.where(empty, np.nan, rng.normal(mean_score - 0.15, 0.08, n).clip(0.05, 1)),
                         "empty": empty.astype(int), "seconds": rng.normal(seconds, 0.1, n).clip(0.05)})


# ---- features and logs
def test_picture_features():
    f = features.picture_features(2000, 1000, [{"label": "Reflective", "score": 0.9}, {"label": "Non-Reflective", "score": 0.5}])
    assert f["megapixels"] == 2.0 and f["aspect"] == 2.0 and f["n_non_reflective"] == 1 and f["share_non_reflective"] == 0.5
    assert f["mean_score"] == pytest.approx(0.7) and f["empty"] == 0
    none = features.picture_features(100, 100, [])
    assert none["empty"] == 1 and math.isnan(none["mean_score"]) and none["n_detections"] == 0


def test_log_reader_filters_by_time_and_version_and_survives_damaged_lines(tmp_path):
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)

    def line(days_ago, version=1):
        return json.dumps({"time_utc": (now - timedelta(days=days_ago)).isoformat(), "version": version, "image_size": [10, 10], "detections": []})
    (tmp_path / "predictions_2026-12-07.jsonl").write_text("\n".join([line(1), line(10), line(2, version=2), "{broken", ""]), encoding="utf-8")
    assert len(logs.read_records(tmp_path, days=7, now=now)) == 2
    assert len(logs.read_records(tmp_path, days=7, now=now, version=1)) == 1
    assert len(logs.read_records(tmp_path, None, now)) == 3


# ---- drift
def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    a = RNG.normal(0, 1, 2000)
    assert drift.psi(a, RNG.normal(0, 1, 500)) < 0.1
    assert drift.psi(a, RNG.normal(1.5, 1, 500)) > 0.2


def test_no_drift_when_nothing_changed(mcfg):
    result = drift.detect(frame(150, seed=1), frame(120, seed=2), mcfg)
    assert result["status"] == "ok" and result["drifted"] == []


def test_drift_is_found_when_the_model_sees_different_things(mcfg):
    live = frame(120, mean_score=0.5, empty_rate=0.5, non_share=0.7, seed=3)
    result = drift.detect(frame(150, seed=1), live, mcfg)
    assert result["status"] == "alert" and {"mean_score", "empty"} <= set(result["drifted"]) and result["share_drifted"] >= 0.3


def test_too_few_pictures_give_no_verdict(mcfg):
    result = drift.detect(frame(150), frame(10), mcfg)
    assert result["status"] == "insufficient_data" and "at least 30" in result["reason"]


def test_a_slow_service_and_more_empty_pictures_are_warnings(mcfg):
    health = drift.service_health(frame(100, seconds=5.0, empty_rate=0.4), frame(100, empty_rate=0.1), mcfg["service"])
    assert health["p95_seconds"]["status"] == "warn" and health["empty_share_increase"]["status"] == "warn"


# ---- retraining decision
def test_retraining_is_recommended_for_drift_new_data_or_age_and_waits_for_approval(mcfg, tmp_path):
    quiet = {"status": "ok", "share_drifted": 0.0, "drifted": []}
    assert dec.decide(quiet, mcfg, 0, 10)["recommend_retrain"] is False
    loud = {"status": "alert", "share_drifted": 0.5, "drifted": ["empty", "mean_score"]}
    d = dec.decide(loud, mcfg, 150, 120)
    assert len(d["reasons"]) == 3 and d["status"] == "pending_approval"
    path = dec.save(d, mcfg)
    assert dec.pending(mcfg) == [path]
    assert dec.resolve_decision(path, True, "puru")["status"] == "approved" and dec.pending(mcfg) == []
    with pytest.raises(ValueError, match="not waiting"):
        dec.resolve_decision(path, False, "someone")


def test_new_labelled_pictures_are_counted(tmp_path):
    (tmp_path / "a").mkdir()
    for name in ("a/1.jpg", "a/2.PNG", "a/notes.txt", "3.jpeg"):
        (tmp_path / name).write_bytes(b"x")
    assert dec.count_new_labelled(tmp_path) == 3 and dec.count_new_labelled(tmp_path / "missing") == 0


# ---- reference and the whole check
def write_cache(mcfg, n=60):
    folder = reference.resolve(mcfg["reference"]["predictions_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    images = {}
    for i in range(n):
        preds = [[10, 10, 50, 50, 0.9, "Reflective"], [60, 60, 90, 90, 0.3, "Non-Reflective"], [1, 1, 5, 5, 0.8, None]] if i % 5 else []
        images[f"img{i}"] = {"size": [1600, 1200], "pred": preds}
    (folder / "arch1_seed44__val.json").write_text(json.dumps({"images": images}), encoding="utf-8")


def test_the_reference_keeps_only_detections_above_the_operating_confidence(mcfg):
    write_cache(mcfg)
    frame_ = reference.build({"model_id": "arch1_seed44", "operating_confidence": 0.5}, 1, mcfg)
    assert len(frame_) == 60 and frame_["n_detections"].max() == 1 and frame_["empty"].sum() == 12
    ref, meta = reference.load(mcfg)
    assert meta["version"] == 1 and len(ref) == 60


def test_a_missing_reference_is_explained(mcfg):
    with pytest.raises(reference.ReferenceError, match="--build-reference"):
        reference.load(mcfg)
    with pytest.raises(reference.ReferenceError, match="run the comparison first"):
        reference.build({"model_id": "x", "operating_confidence": 0.5}, 1, mcfg)


def test_the_whole_check_writes_a_report_and_a_pending_recommendation(mcfg, tmp_path):
    write_cache(mcfg)
    reference.build({"model_id": "arch1_seed44", "operating_confidence": 0.5}, 1, mcfg)
    now = datetime.now(timezone.utc)
    folder = tmp_path / "logs"
    folder.mkdir()
    rows = []
    for i in range(80):                                   # live traffic: nothing found in most pictures
        found = i % 8 == 0
        rows.append(json.dumps({"time_utc": now.isoformat(), "version": 1, "alias": "production", "image_size": [1600, 1200], "seconds": 0.5,
                                "detections": [{"label": "Reflective", "score": 0.6, "box": [0, 0, 5, 5]}] if found else []}))
    (folder / f"predictions_{now:%Y-%m-%d}.jsonl").write_text("\n".join(rows), encoding="utf-8")
    result = monitoring.check(mcfg, {"registered_utc": (now - timedelta(days=100)).isoformat()})
    assert result["drift"]["status"] == "alert" and "empty" in result["drift"]["drifted"]
    assert result["decision"]["recommend_retrain"] and result["decision_path"]
    text = open(result["report"], encoding="utf-8").read()
    assert "Retraining is recommended" in text and "| empty |" in text and "100 days old" in text


def test_evidently_report_is_written(mcfg, tmp_path):
    pytest.importorskip("evidently")
    path = tmp_path / "ev.html"
    assert report.evidently_html(frame(80, seed=1), frame(60, seed=2), mcfg["drift"]["features"], path) and path.stat().st_size > 1000


def test_the_result_is_handed_to_prometheus_and_a_missing_gateway_is_harmless(mcfg):
    from src.monitoring import metrics_push
    result = drift.detect(frame(150, seed=1), frame(120, mean_score=0.5, empty_rate=0.5, seed=3), mcfg)
    decision = dec.decide(result, mcfg, 0, None)
    pushed = {}
    cfg = {"enabled": True, "url": "http://127.0.0.1:9091"}
    assert metrics_push.push(result, decision, 1, cfg, pusher=lambda url, job, registry: pushed.update(url=url, job=job, registry=registry))
    assert pushed["url"] == "127.0.0.1:9091" and pushed["job"] == "road_sign_monitoring"
    samples = {s.name: s.value for m in pushed["registry"].collect() for s in m.samples if not s.labels}
    assert samples["roadsign_drift_status"] == 2 and samples["roadsign_retrain_recommended"] == 1 and samples["roadsign_retrain_pending_approval"] == 1

    def refuse(**kw):
        raise ConnectionRefusedError()
    assert metrics_push.push(result, decision, 0, cfg, pusher=lambda *a, **k: refuse()) is False
    assert metrics_push.push(result, decision, 0, {"enabled": False}) is False
