import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.dashboard import exports
from src.dashboard.api import ApiClient, ApiError
from src.serving.app import create_app
from src.serving.engine import ModelUnavailable
from tests.test_serving import DATA_CFG, fake_model, jpeg, settings  # noqa: F401 - fixtures

PAGES = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "views"


def det(label, score, box=(10, 20, 60, 80)):
    return {"label": label, "score": score, "box": list(box), "class_id": 0}


def result(name="a.jpg", dets=None, ok=True):
    if not ok:
        return {"filename": name, "ok": False, "status": 400, "error": "bad picture"}
    return {"filename": name, "ok": True, "request_id": "r1", "seconds": 0.4, "unclassified_small": 0, "model_label": "m v1",
            "detections": dets if dets is not None else [det("Reflective", 0.9), det("Non-Reflective", 0.4, (100, 100, 150, 160))]}


def test_rows_flag_low_scores_and_keep_empty_and_failed_pictures():
    table = exports.rows([result(), result("b.jpg", []), result("c.jpg", ok=False)], review_below=0.6)
    assert [t["review"] for t in table[:2]] == ["", "yes"]
    assert table[2]["note"] == "no sign found" and table[3]["note"].startswith("failed")


def test_csv_has_header_and_all_rows():
    text = exports.to_csv(exports.rows([result()], 0.6)).decode("utf-8-sig")
    assert text.splitlines()[0].startswith("file,model") and len(text.splitlines()) == 3


def test_summary_counts_signs_by_label():
    s = exports.summarise([result(), result("b.jpg", []), result("c.jpg", ok=False)])
    assert (s["images"], s["failed"], s["signs"], s["empty"]) == (3, 1, 2, 1) and s["by_label"] == {"Reflective": 1, "Non-Reflective": 1}


def test_zip_of_annotated_pictures_has_one_png_per_picture_even_with_equal_names():
    run = {"results": [result("a.jpg"), result("a.png")]}
    z = zipfile.ZipFile(io.BytesIO(exports.annotated_zip(run, {"a.jpg": jpeg(), "a.png": jpeg()})))
    assert sorted(z.namelist()) == ["a_2_annotated.png", "a_annotated.png"]
    assert Image.open(io.BytesIO(z.read("a_annotated.png"))).format == "PNG"


def test_uploaded_zip_is_unpacked_filtered_and_limited():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for n in ("x/1.jpg", "x/2.png", "x/notes.txt", "__MACOSX/3.jpg", "x/.hidden.jpg"):
            z.writestr(n, jpeg())
    pictures, notes = exports.expand_zip(buffer.getvalue(), 10, 1)
    assert [n for n, _ in pictures] == ["1.jpg"] and "skipped" in notes[0]
    with pytest.raises(ValueError):
        exports.expand_zip(buffer.getvalue(), 0.00001, 10)


def test_models_are_matched_by_overlap():
    a = [det("Reflective", 0.9), det("Reflective", 0.8, (200, 200, 260, 260)), det("Non-Reflective", 0.7, (400, 400, 450, 450))]
    b = [det("Reflective", 0.85, (12, 22, 62, 82)), det("Non-Reflective", 0.6, (202, 202, 262, 262)), det("Reflective", 0.5, (700, 700, 740, 740))]
    m = exports.match_detections(a, b)
    assert len(m["agree"]) == 1 and len(m["label_differs"]) == 1 and len(m["only_a"]) == 1 and len(m["only_b"]) == 1


def test_card_metrics_are_flattened():
    rows = exports.flatten_metrics({"f1": {"mean": 0.78, "std": 0.02}, "n": 5, "x": {"mean": None, "std": None}, "flag": True})
    assert rows == [{"metric": "f1", "value": 0.78, "std": 0.02}, {"metric": "n", "value": 5.0, "std": None}]


# ---- the API client against the real service (stubbed model)
@pytest.fixture
def api(settings):
    models = {"production": fake_model(), "challenger": fake_model("challenger", "arch2", 1)}
    def loader(alias):
        if alias not in models:
            raise ModelUnavailable(f"the registered model has no version with the alias '{alias}'")
        return models[alias]
    app = create_app(settings, DATA_CFG, loader=loader)
    with TestClient(app) as http:
        yield ApiClient("http://testserver", session=http), settings


def test_batch_endpoint_predicts_each_picture_and_reports_failures(api):
    client, _ = api
    answer = client.predict_batch([("a.jpg", jpeg(), "image/jpeg"), ("b.txt", b"hello", "text/plain"), ("c.jpg", jpeg(), "image/jpeg")])
    assert answer["images"] == 3 and answer["failed"] == 1 and answer["signs"] == 2
    assert [r["ok"] for r in answer["results"]] == [True, False, True] and answer["results"][1]["status"] == 415
    assert answer["signs_by_label"] == {"Non-Reflective": 2} and "model" not in answer["results"][0]


def test_batch_endpoint_limits_the_number_of_pictures(api):
    client, settings = api
    settings["limits"]["max_batch_files"] = 2
    with pytest.raises(ApiError, match="at most 2"):
        client.predict_batch([(f"{i}.jpg", jpeg(), "image/jpeg") for i in range(3)])


def test_client_turns_failures_into_readable_errors(api):
    client, _ = api
    with pytest.raises(ApiError, match="no version with the alias"):
        client.model("nope")
    with pytest.raises(ApiError, match="Cannot reach"):
        ApiClient("http://127.0.0.1:9", timeout=1).health()


# ---- the pages start without errors
@pytest.fixture
def fake_api(monkeypatch):
    info = {"architecture": "arch1", "registered_model": "road-sign-arch1-yolo26s", "version": 1, "alias": "production", "operating_confidence": 0.49,
            "detector_imgsz": 640, "training_run": "full_x", "registered_utc": "2026-12-06T05:38:10+00:00",
            "validation": {"precision": {"mean": 0.8, "std": 0.02}, "recall": {"mean": 0.75, "std": 0.03}, "f1": {"mean": 0.776, "std": 0.02}},
            "test": None, "dataset": {"fingerprint": "abc"}, "caveats": ["small test set"]}

    def call(self, method, path, **kw):
        if path == "/models":
            return {"production": {"loaded": True, "architecture": "arch1", "version": 1}, "challenger": {"loaded": True, "architecture": "arch2", "version": 1}}
        if path == "/ready":
            return {"status": "ready", "model": info}
        if path == "/health":
            return {"status": "alive", "uptime_seconds": 12}
        return info
    monkeypatch.setattr(ApiClient, "_call", call)


@pytest.mark.parametrize("page", ["detect", "compare", "model_info", "performance", "data_limits", "monitoring", "service"])
def test_every_page_renders_without_an_exception(fake_api, page):
    at = AppTest.from_file(str(PAGES / f"{page}.py"), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_pages_explain_when_the_service_is_down(monkeypatch):
    def down(self, method, path, **kw):
        raise ApiError("Cannot reach the prediction service")
    monkeypatch.setattr(ApiClient, "_call", down)
    at = AppTest.from_file(str(PAGES / "detect.py"), default_timeout=30)
    at.run()
    assert not at.exception and any("Cannot reach" in e.value for e in at.error)


def test_detect_page_offers_single_and_batch_modes(fake_api):
    at = AppTest.from_file(str(PAGES / "detect.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.radio[0].options == ["Single picture", "Batch (many pictures or a zip)"]
    at.radio[0].set_value("Batch (many pictures or a zip)").run()
    assert not at.exception


def test_single_picture_prediction_through_the_client(api):
    client, _ = api
    body = client.predict(jpeg(), "one.jpg", "image/jpeg", "challenger")
    assert body["count"] == 1 and body["model"]["alias"] == "challenger"
    rows = exports.rows([{"filename": "one.jpg", "ok": True, **{k: v for k, v in body.items() if k != "model"}}], 0.6)
    assert rows[0]["label"] == "Non-Reflective"


def test_nested_settings_become_readable_rows():
    rows = exports.flatten_dict({"fingerprint": "abc", "counts": {"train": 695, "valid": 153}, "classes": ["Reflective", "Non-Reflective"], "note": None, "none": []})
    assert {"Item": "Counts / Train", "Value": "695"} in rows
    assert {"Item": "Classes", "Value": "Reflective, Non-Reflective"} in rows
    assert {"Item": "Note", "Value": "–"} in rows and {"Item": "None", "Value": "none"} in rows


def test_no_page_shows_raw_json():
    import re
    for page in PAGES.glob("*.py"):
        assert not re.search(r"st\.json\(", page.read_text(encoding="utf-8")), page.name


def test_no_page_line_hands_a_streamlit_call_to_a_conditional_expression():
    """`a.dataframe(x) if y else a.caption(z)` makes Streamlit print the returned object (a wall of API documentation)."""
    import re
    for page in PAGES.glob("*.py"):
        assert not re.search(r"^\s*\w+\.(dataframe|caption|write|markdown|image)\(.*\)\s+if\s+.*\s+else\s+\w+\.", page.read_text(encoding="utf-8"), re.M), page.name


def test_the_pages_folder_is_not_called_pages():
    """Streamlit auto-lists a folder named 'pages' next to the entry script, which duplicates the navigation."""
    assert not (PAGES.parent / "pages").exists()


# ---- the PDF report
def _run(n=1, with_failure=False):
    from src.dashboard import report  # noqa: F401
    results = [result(f"p{i}.jpg") for i in range(n)]
    if with_failure:
        results.append(result("bad.jpg", ok=False))
    return {"id": "x", "model": {"registered_model": "road-sign-arch1-yolo26s", "version": 3, "architecture": "arch1", "alias": "production", "training_run": "full_x"},
            "confidence": 0.49, "seconds": 1.0, "results": results, "uploads": {r["filename"]: jpeg((400, 300)) for r in results if r["ok"]}}


def test_pdf_report_for_a_single_picture():
    PdfReader = pytest.importorskip("pypdf").PdfReader

    from src.dashboard import report
    pdf = report.build_pdf(_run(1), 0.6, ["small test set"])
    assert pdf.startswith(b"%PDF")
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    assert "Road-sign reflectivity report" in text and "p0.jpg" in text and "Non-Reflective" in text and "small test set" in text


def test_pdf_report_for_a_batch_lists_every_picture_and_failures_and_odd_file_names():
    PdfReader = pytest.importorskip("pypdf").PdfReader

    from src.dashboard import report
    run = _run(3, with_failure=True)
    run["results"][0]["filename"] = "schild_ü_标.jpg"
    run["uploads"]["schild_ü_标.jpg"] = run["uploads"].pop("p0.jpg")
    reader = PdfReader(io.BytesIO(report.build_pdf(run, 0.6)))
    text = " ".join(page.extract_text() for page in reader.pages)
    assert len(reader.pages) >= 2 and "bad.jpg" in text and "could not be used" in text and "p2.jpg" in text


def test_comparison_pdf_report():
    PdfReader = pytest.importorskip("pypdf").PdfReader
    from src.dashboard import report
    a = {"detections": [det("Reflective", 0.9), det("Non-Reflective", 0.7, (200, 200, 260, 260))], "confidence_used": 0.49, "seconds": 0.4,
         "model": {"registered_model": "road-sign-arch1", "version": 3}}
    b = {"detections": [det("Reflective", 0.85, (12, 22, 62, 82)), det("Reflective", 0.6, (202, 202, 262, 262)), det("Reflective", 0.5, (400, 400, 450, 450))],
         "confidence_used": 0.72, "seconds": 0.9, "model": {"registered_model": "road-sign-arch2", "version": 1}}
    match = exports.match_detections(a["detections"], b["detections"])
    pdf = report.build_compare_pdf("x.jpg", jpeg((600, 400)), "production", a, "challenger", b, match, None, ["small test set"])
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Model comparison report" in text and "label differs" in text and "only challenger" in text and "small test set" in text
    assert report.build_compare_pdf("x.jpg", jpeg(), "production", a, "challenger", b, match, 0.4)[:4] == b"%PDF"


def test_the_monitoring_page_shows_the_latest_report(fake_api, tmp_path, monkeypatch):
    import json

    from src.dashboard import monitoring_data
    folder = tmp_path / "reports" / "20261207_030000"
    folder.mkdir(parents=True)
    feature = {"test": "ks+psi", "psi": 0.31, "p_value": 0.001, "reference_mean": 0.8, "current_mean": 0.5, "status": "alert", "drifted": True}
    (folder / "monitoring_report.json").write_text(json.dumps({
        "drift": {"status": "alert", "drifted": ["mean_score"], "share_drifted": 0.4, "n_current": 90, "n_reference": 153, "features": {"mean_score": feature}, "service": {}},
        "decision": {"recommend_retrain": True, "reasons": ["40% of the features drifted"], "status": "pending_approval", "new_labelled_images": 0},
        "reference": {"model_id": "arch1_seed44", "version": 1, "operating_confidence": 0.49}}), encoding="utf-8")
    monkeypatch.setattr(monitoring_data, "latest_report", lambda f: (json.loads((folder / "monitoring_report.json").read_text()), folder))
    at = AppTest.from_file(str(PAGES / "monitoring.py"), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Retraining is recommended" in w.value for w in at.warning)


def test_monitoring_data_readers(tmp_path):
    import json

    from src.dashboard import monitoring_data
    assert monitoring_data.latest_report(tmp_path) is None and monitoring_data.history(tmp_path) == [] and monitoring_data.decisions(tmp_path) == []
    for stamp, status in (("20261201_030000", "ok"), ("20261202_030000", "alert")):
        folder = tmp_path / "reports" / stamp
        folder.mkdir(parents=True)
        (folder / "monitoring_report.json").write_text(json.dumps({"drift": {"status": status, "share_drifted": 0.5 if status == "alert" else 0, "n_current": 50},
                                                                   "decision": {"recommend_retrain": status == "alert"}}), encoding="utf-8")
    assert [r["status"] for r in monitoring_data.history(tmp_path)] == ["ok", "alert"]
    report, folder = monitoring_data.latest_report(tmp_path)
    assert report["drift"]["status"] == "alert" and folder.name == "20261202_030000"
