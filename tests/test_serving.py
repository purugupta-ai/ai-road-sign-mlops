import base64
import io
import json
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.registry import store
from src.serving import engine, preprocess
from src.serving.app import create_app
from src.serving.engine import LoadedModel, ModelUnavailable

DATA_CFG = {"processing": {"crop_bars": True, "bar_threshold": 10, "min_content_fraction": 0.3, "crop_margin": 0.1, "min_crop_side_px": 24},
            "letterbox": {"thumb_max_side": 256, "black_max_value": 10, "min_pad_fraction": 0.05}}


def jpeg(size=(200, 120), color=(120, 140, 160), bars=0, orientation=None) -> bytes:
    image = Image.new("RGB", size, (0, 0, 0))
    image.paste(Image.new("RGB", (size[0] - 2 * bars, size[1]), color), (bars, 0))
    out = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    image.save(out, format="JPEG", exif=exif)
    return out.getvalue()


# ----------------------------------------------------------------------------- preprocessing
def test_black_bars_are_cut_and_the_offset_is_remembered():
    prepared = preprocess.prepare(jpeg((300, 120), bars=40), DATA_CFG["processing"], DATA_CFG["letterbox"])
    assert prepared.bars_cut and prepared.image.size[0] < 300 and 36 <= prepared.offset[0] <= 44 and prepared.upright_size == (300, 120)


def test_a_picture_without_bars_is_left_alone():
    prepared = preprocess.prepare(jpeg((200, 120)), DATA_CFG["processing"], DATA_CFG["letterbox"])
    assert not prepared.bars_cut and prepared.offset == (0, 0) and prepared.image.size == (200, 120)


def test_exif_rotation_is_applied_before_anything_else():
    prepared = preprocess.prepare(jpeg((200, 100), orientation=6), DATA_CFG["processing"], DATA_CFG["letterbox"])   # 6 = rotate 90
    assert prepared.upright_size == (100, 200)


def test_bad_uploads_are_rejected_with_a_readable_reason():
    with pytest.raises(preprocess.ImageRejected, match="not a readable image"):
        preprocess.open_checked(b"not an image", 40, 32)
    with pytest.raises(preprocess.ImageRejected, match="too small"):
        preprocess.open_checked(jpeg((20, 20)), 40, 32)
    with pytest.raises(preprocess.ImageRejected, match="megapixels"):
        preprocess.open_checked(jpeg((2000, 1000)), 1, 32)


# ----------------------------------------------------------------------------- engines
class StubPredictor:
    def __init__(self):
        self.out = [{"box": (0, 0, 10, 10), "det_conf": 0.9, "label": "Non-Reflective", "class_id": 1, "probabilities": [0.2, 0.8]},
                    {"box": (5, 5, 20, 20), "det_conf": 0.5, "label": "Reflective", "class_id": 0, "probabilities": [0.6, 0.4]},
                    {"box": (0, 0, 3, 3), "det_conf": 0.7, "label": None, "class_id": None, "probabilities": None}]

    def predict(self, image):
        return self.out


def test_architecture_2_scores_a_sign_as_detector_confidence_times_class_probability():
    predict = engine.arch2_predict_fn(StubPredictor(), 0.05)
    result = predict(Image.new("RGB", (50, 50)), 0.25)
    assert [(d["label"], round(d["score"], 2)) for d in result["detections"]] == [("Non-Reflective", 0.72), ("Reflective", 0.3)]
    assert result["unclassified_small"] == 1
    assert [d["label"] for d in predict(Image.new("RGB", (50, 50)), 0.5)["detections"]] == ["Non-Reflective"]


def test_damaged_model_files_are_refused(tmp_path):
    (tmp_path / "detector.pt").write_bytes(b"weights")
    card = {"files": {"detector.pt": {"sha256": store.file_sha256(tmp_path / "detector.pt")}}}
    engine.verify_files(tmp_path, card)
    (tmp_path / "detector.pt").write_bytes(b"tampered")
    with pytest.raises(ModelUnavailable, match="checksum"):
        engine.verify_files(tmp_path, card)
    (tmp_path / "detector.pt").unlink()
    with pytest.raises(ModelUnavailable, match="missing"):
        engine.verify_files(tmp_path, card)


def test_a_version_is_downloaded_from_the_registry_once_and_then_read_from_the_cache(tmp_path):
    client = store.client_for("sqlite:///" + (tmp_path / "m.db").as_posix())
    experiment = client.create_experiment("reg", artifact_location=(tmp_path / "art").as_uri())
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    store.ensure_model(client, "m-arch1", "d")
    version = store.register_version(client, experiment, "m-arch1", {"detector.pt": weights}, {"operating_confidence": 0.5}, {"val_f1": "0.8"}, {})
    store.move_alias(client, "m-arch1", "production", version)
    number, folder, card = engine.fetch(client, "m-arch1", "production", tmp_path / "cache")
    assert number == 1 and card["operating_confidence"] == 0.5 and (folder / "detector.pt").read_bytes() == b"weights"
    (tmp_path / "art").rename(tmp_path / "art_gone")                                   # the registry files disappear: the cache is enough
    assert engine.fetch(client, "m-arch1", "production", tmp_path / "cache")[0] == 1
    with pytest.raises(ModelUnavailable, match="no version with the alias"):
        engine.fetch(client, "m-arch1", "challenger", tmp_path / "cache")


# ----------------------------------------------------------------------------- the web service
def fake_model(alias="production", arch="arch1", version=3, seen=None):
    def predict_fn(image, conf):
        if seen is not None:
            seen.append((image.size, conf))
        return {"detections": [{"box": [10.0, 20.0, 60.0, 80.0], "label": "Non-Reflective", "score": 0.8, "class_id": 1}], "unclassified_small": 2}
    card = {"operating_confidence": 0.49, "training_run": "full_x", "model_id": f"{arch}_seed44", "positive_class": "Non-Reflective",
            "class_names": {"0": "Reflective", "1": "Non-Reflective"}, "validation": {"f1": 0.78}, "test": None, "dataset": {"fingerprint": "abc"}, "caveats": ["small test set"]}
    return LoadedModel(arch, f"road-sign-{arch}", version, alias, card, predict_fn)


@pytest.fixture
def settings(tmp_path):
    return {"registry": {"models": {"arch1": "a", "arch2": "b"}, "default_alias": "production", "other_aliases": ["challenger"], "cache_dir": str(tmp_path / "c")},
            "device": "cpu", "limits": {"max_upload_mb": 1, "max_megapixels": 5, "min_side_px": 32, "allowed_types": ["image/jpeg", "image/png"]},
            "cors_origins": ["http://localhost:8501"], "api_key_env": "ROAD_SIGN_TEST_KEY",
            "prediction_log": {"dir": str(tmp_path / "log"), "save_images": False}}


def client_for(settings, models=None, tmp=None, monkeypatch=None):
    models = {"production": fake_model()} if models is None else models

    def loader(alias):
        if alias not in models:
            raise ModelUnavailable(f"the registered model has no version with the alias '{alias}'")
        return models[alias]
    import src.serving.app as app_module
    if monkeypatch:
        monkeypatch.setattr(app_module, "resolve", lambda text: tmp / text if not os.path.isabs(text) else __import__("pathlib").Path(text))
    return TestClient(create_app(settings, DATA_CFG, loader=loader))


def post(client, data=None, name="a.jpg", content_type="image/jpeg", **params):
    return client.post("/predict", params=params, files={"file": (name, data if data is not None else jpeg(), content_type)})


def test_health_ready_and_model_endpoints(settings):
    with client_for(settings) as c:
        assert c.get("/health").json()["status"] == "alive"
        assert c.get("/ready").json()["status"] == "ready"
        info = c.get("/model").json()
        assert info["version"] == 3 and info["operating_confidence"] == 0.49 and info["validation"] == {"f1": 0.78}
        assert c.get("/models").json()["production"]["loaded"] is True
        assert c.get("/models").json()["challenger"]["loaded"] is False


def test_predict_returns_boxes_in_the_uploaded_pictures_coordinates(settings):
    seen = []
    with client_for(settings, {"production": fake_model(seen=seen)}) as c:
        body = post(c, jpeg((300, 120), bars=40)).json()
    assert body["count"] == 1 and body["image"]["black_bars_cut"] is True and body["unclassified_small"] == 2
    box = body["detections"][0]["box"]
    assert 46 <= box[0] <= 54 and box[1] == 20.0 and box[2] - box[0] == 50.0                       # moved right by the bar width
    assert seen[-1][1] == 0.49 and seen[-1][0][0] < 300                                              # the model saw the cut picture, with its own confidence


def test_a_caller_can_change_the_confidence_and_ask_for_the_drawn_picture(settings):
    seen = []
    with client_for(settings, {"production": fake_model(seen=seen)}) as c:
        body = post(c, conf=0.7, draw="true").json()
    assert seen[-1][1] == 0.7 and body["confidence_used"] == 0.7
    png = Image.open(io.BytesIO(base64.b64decode(body["annotated_png_base64"])))
    assert png.size == (200, 120)


def test_bad_requests_get_clear_errors(settings):
    with client_for(settings) as c:
        assert post(c, content_type="text/plain").status_code == 415
        assert post(c, b"x" * (2 * 1024 * 1024)).status_code == 413
        r = post(c, b"not an image")
        assert r.status_code == 400 and "not a readable image" in r.json()["detail"]
        assert post(c, jpeg((20, 20))).status_code == 400
        assert post(c, conf=5).status_code == 422
        assert post(c, model="challenger").status_code == 404


def test_the_service_starts_without_a_model_and_says_it_is_not_ready(settings):
    with client_for(settings, models={}) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert post(c).status_code == 503


def test_the_challenger_can_be_asked_for_and_reload_picks_up_a_new_version(settings):
    models = {"production": fake_model(), "challenger": fake_model("challenger", "arch2", 1)}
    with client_for(settings, models) as c:
        assert post(c, model="challenger").json()["model"]["architecture"] == "arch2"
        models["production"] = fake_model(version=4)
        assert c.get("/model").json()["version"] == 3
        assert c.post("/reload").json()["production"]["version"] == 4
        assert c.get("/model").json()["version"] == 4


def test_the_api_key_is_required_only_when_it_is_configured(settings, monkeypatch):
    with client_for(settings) as c:
        assert post(c).status_code == 200
        monkeypatch.setenv("ROAD_SIGN_TEST_KEY", "secret")
        assert post(c).status_code == 401
        assert c.post("/reload").status_code == 401
        assert c.get("/health").status_code == 200
        r = c.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")}, headers={"X-API-Key": "secret"})
        assert r.status_code == 200


def test_every_prediction_is_logged_without_storing_the_picture(settings, tmp_path):
    with client_for(settings) as c:
        request_id = post(c).json()["request_id"]
    files = list((tmp_path / "log").glob("predictions_*.jsonl"))
    record = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert record["request_id"] == request_id and record["version"] == 3 and record["detections"][0]["label"] == "Non-Reflective"
    assert len(record["image_sha256"]) == 64 and not (tmp_path / "log" / "images").exists()


def test_prometheus_metrics_count_requests_and_detections(settings):
    with client_for(settings) as c:
        post(c)
        post(c, b"junk")
        text = c.get("/metrics").text
    assert 'roadsign_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert 'roadsign_detections_total{architecture="arch1",label="Non-Reflective"} 1.0' in text
    assert "roadsign_rejected_uploads_total" in text and 'roadsign_model_info{alias="production",architecture="arch1",version="3"} 1.0' in text


def test_a_warm_up_prediction_runs_when_a_model_is_loaded_and_never_blocks_serving(settings):
    seen = []
    with client_for(settings, {"production": fake_model(seen=seen)}) as c:
        assert c.get("/ready").status_code == 200
    assert len(seen) == 1 and seen[0][0] == (640, 480)                      # the throw-away picture, before any request

    def broken(image, conf):
        raise RuntimeError("boom")
    model = fake_model()
    model.predict_fn = broken
    with client_for(settings, {"production": model}) as c:
        assert c.get("/ready").status_code == 200                           # a failing warm-up is logged, the service still starts
    quiet = {**settings, "warmup": False}
    seen.clear()
    with client_for(quiet, {"production": fake_model(seen=seen)}):
        pass
    assert seen == []


def test_predict_image_answers_with_the_picture_itself(settings):
    with client_for(settings) as c:
        r = c.post("/predict/image", files={"file": ("a.jpg", jpeg((200, 120)), "image/jpeg")})
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert r.headers["x-sign-count"] == "1" and len(r.headers["x-request-id"]) == 12
        picture = Image.open(io.BytesIO(r.content)).convert("RGB")
        assert picture.size == (200, 120)
        assert picture.getpixel((30, 20)) == (216, 90, 48)                  # the Non-Reflective box edge is orange-red
        assert c.post("/predict/image", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 415


def test_test_traffic_is_answered_but_not_logged_or_counted(settings, tmp_path):
    with client_for(settings) as c:
        real = post(c).json()
        test = c.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")}, headers={"X-Test-Traffic": "1"}).json()
        batch = c.post("/predict/batch", files=[("files", ("a.jpg", jpeg(), "image/jpeg"))], headers={"X-Test-Traffic": "true"}).json()
        image = c.post("/predict/image", files={"file": ("a.jpg", jpeg(), "image/jpeg")}, headers={"X-Test-Traffic": "yes"})
        text = c.get("/metrics").text
    assert test["count"] == 1 and test["test_traffic"] is True and "test_traffic" not in real
    assert batch["images"] == 1 and batch["results"][0]["test_traffic"] is True and image.status_code == 200
    lines = [json.loads(line) for f in (tmp_path / "log").glob("predictions_*.jsonl") for line in f.read_text(encoding="utf-8").splitlines()]
    assert [r["request_id"] for r in lines] == [real["request_id"]]                  # only the real picture was logged
    assert 'roadsign_detections_total{architecture="arch1",label="Non-Reflective"} 1.0' in text    # and counted once
    assert 'roadsign_requests_total{endpoint="/predict",status="200"} 2.0' in text    # requests are still counted for service health


def test_any_other_header_value_counts_as_real_traffic(settings, tmp_path):
    with client_for(settings) as c:
        body = c.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")}, headers={"X-Test-Traffic": "0"}).json()
    assert "test_traffic" not in body
    assert len(list((tmp_path / "log").glob("predictions_*.jsonl"))) == 1


def test_preload_loads_the_other_model_in_the_background_and_a_failure_is_harmless(settings):
    models = {"production": fake_model(), "challenger": fake_model("challenger", "arch2", 1)}
    with client_for({**settings, "preload": ["challenger"]}, models) as c:
        service = c.app.state.service
        service.preload_thread.join(timeout=10)
        assert "challenger" in service.models                                # loaded before anyone asked
        assert post(c, model="challenger").status_code == 200
    with client_for({**settings, "preload": ["challenger"]}, {"production": fake_model()}) as c:   # no challenger exists
        c.app.state.service.preload_thread.join(timeout=10)
        assert c.get("/ready").status_code == 200                            # serving is unaffected
    with client_for(settings, models) as c:                                  # default: nothing preloaded
        assert c.app.state.service.preload_thread is None and "challenger" not in c.app.state.service.models
