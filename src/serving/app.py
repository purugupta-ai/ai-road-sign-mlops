"""The prediction service.

    python -m src.serving.run                      http://127.0.0.1:8000  (documentation at /docs)

GET  /health            the process is alive
GET  /ready             a model is loaded (503 otherwise)
GET  /model             which registry version serves, its operating confidence and scores
GET  /models            the aliases that can be asked for (production, challenger) and their versions
POST /predict           multipart upload "file"; JSON result; query: model=production|challenger, conf=0.01..0.99, draw=true
POST /predict/image     the same, answered with the picture itself, boxes drawn on it
POST /predict/batch     several pictures in one request (field "files"); one result per picture, a bad picture does not stop the others
POST /reload            fetch the registry again (after a new model is promoted)
GET  /metrics           Prometheus metrics

The service never hard-codes a model path: it asks the MLflow registry for the version that holds the alias.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.serving import engine, preprocess
from src.serving.draw import LABEL_COLORS, draw_boxes  # noqa: F401 - re-exported
from src.serving.records import Metrics, PredictionLog
from src.validation.common import git_info, load_config, resolve

log = logging.getLogger("roadsign.serving")


def load_settings(path: str | None = None) -> dict:
    """configs/serving_config.yaml, or the file named by the environment variable ROAD_SIGN_SERVING_CONFIG (Docker uses serving_docker.yaml)."""
    path = path or os.environ.get("ROAD_SIGN_SERVING_CONFIG") or "configs/serving_config.yaml"
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


class Service:
    """Holds the models that are loaded and the shared helpers."""

    def __init__(self, settings: dict, data_cfg: dict, client=None, loader=None):
        self.s, self.data_cfg, self.client = settings, data_cfg, client
        self.loader = loader or self._registry_loader
        self.models: dict[str, engine.LoadedModel] = {}
        self.errors: dict[str, str] = {}
        self.metrics = Metrics()
        plog = settings["prediction_log"]
        self.prediction_log = PredictionLog(resolve(plog["dir"]), bool(plog.get("save_images", False)))
        self.started = time.time()
        self.lock = threading.RLock()            # one load at a time: a request and the background preload never load the same model twice
        self.preload_thread: threading.Thread | None = None

    def _registry_loader(self, alias: str) -> engine.LoadedModel:
        """The version with this alias: tries each architecture's registered model until one holds the alias."""
        reg, last = self.s["registry"], None
        if reg.get("source", "registry") == "bundle":
            return engine.load_from_bundle(resolve(reg["cache_dir"]), alias, self.s["device"], self.data_cfg["processing"])
        for arch, name in reg["models"].items():
            try:
                return engine.load_from_registry(self.client, arch, name, alias, resolve(reg["cache_dir"]), self.s["device"],
                                                 self.data_cfg["processing"])
            except engine.ModelUnavailable as error:
                last = error
        raise last or engine.ModelUnavailable(f"no model has the alias '{alias}'")

    def warm_up(self, model: engine.LoadedModel) -> None:
        """One throw-away prediction: the first call is slow (library start-up), so the first real request must not pay for it."""
        if not self.s.get("warmup", True):
            return
        started = time.time()
        try:
            model.predict(Image.new("RGB", (640, 480), (128, 128, 128)))
            log.info("warm-up of %s v%s took %.1f s", model.name, model.version, time.time() - started)
        except Exception as error:                                           # noqa: BLE001 - never block serving on the warm-up
            log.warning("warm-up failed (the first request will be slow): %s", error)

    def load(self, alias: str) -> engine.LoadedModel:
        with self.lock:
            model = self.loader(alias)
            self.warm_up(model)
            self.models[alias] = model
            self.errors.pop(alias, None)
            self.metrics.model.labels(alias, model.arch, str(model.version)).set(1)
            log.info("loaded %s v%s (%s) as %s", model.name, model.version, model.arch, alias)
            return model

    def get(self, alias: str) -> engine.LoadedModel:
        if alias not in self.models:
            try:
                with self.lock:
                    if alias not in self.models:                  # a request may have waited while the preload loaded it
                        self.load(alias)
            except engine.ModelUnavailable as error:
                self.errors[alias] = str(error)
                raise HTTPException(503 if alias == self.s["registry"]["default_alias"] else 404, detail=str(error)) from error
        return self.models[alias]

    def start_preload(self) -> None:
        """Optional (setting 'preload'): load the other aliases in the background after the default one, so the first
        'compare' after a restart is not slow. The service is already ready; a failure here is only logged."""
        aliases = [a for a in self.s.get("preload", []) or [] if a not in self.models]
        if not aliases:
            return

        def work():
            for alias in aliases:
                try:
                    self.get(alias)
                except Exception as error:                        # noqa: BLE001 - never harms serving
                    log.warning("preload of '%s' failed (it loads on first use instead): %s", alias, getattr(error, "detail", error))
        self.preload_thread = threading.Thread(target=work, name="preload", daemon=True)
        self.preload_thread.start()


def create_app(settings: dict | None = None, data_cfg: dict | None = None, loader=None, client=None) -> FastAPI:
    settings = settings or load_settings()
    data_cfg = data_cfg or load_config("configs/data_config.yaml")
    if client is None and loader is None and settings["registry"].get("source", "registry") == "registry":
        from src.registry import store
        from src.tracking.mlflow_utils import default_uri, load_settings as mlflow_settings
        client = store.client_for(settings["registry"]["tracking_uri"] or default_uri(mlflow_settings()))
    service = Service(settings, data_cfg, client, loader)
    limits = settings["limits"]
    Image.MAX_IMAGE_PIXELS = int(limits["max_megapixels"] * 1_000_000 * 2)    # Pillow's own bomb guard, looser than ours

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            service.load(settings["registry"]["default_alias"])
        except Exception as error:                                           # noqa: BLE001 - the service stays up and reports not ready
            service.errors[settings["registry"]["default_alias"]] = str(error)
            log.error("no model loaded at start: %s", error)
        service.start_preload()
        yield

    app = FastAPI(title="Road sign reflectivity API", version="1.0", lifespan=lifespan,
                  description="Detects road signs and says whether each is Reflective or Non-Reflective. "
                              "The model is read from the MLflow model registry.")
    app.add_middleware(CORSMiddleware, allow_origins=settings["cors_origins"], allow_methods=["*"], allow_headers=["*"])
    app.state.service = service

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.environ.get(settings.get("api_key_env", ""), "")
        if expected and x_api_key != expected:
            raise HTTPException(401, detail="missing or wrong X-API-Key header")

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        service.metrics.requests.labels(request.url.path, str(response.status_code)).inc()
        return response

    @app.get("/health", tags=["status"])
    def health():
        return {"status": "alive", "uptime_seconds": round(time.time() - service.started, 1)}

    @app.get("/ready", tags=["status"])
    def ready():
        default = settings["registry"]["default_alias"]
        if default not in service.models:
            raise HTTPException(503, detail=service.errors.get(default, "no model loaded yet"))
        return {"status": "ready", "model": service.models[default].info() | {"validation": None, "test": None, "dataset": None}}

    @app.get("/model", tags=["model"])
    def model_info(model: str = Query(default=None, description="alias: production or challenger")):
        return service.get(model or settings["registry"]["default_alias"]).info()

    @app.get("/models", tags=["model"])
    def models():
        out = {}
        for alias in [settings["registry"]["default_alias"], *settings["registry"].get("other_aliases", [])]:
            try:
                m = service.get(alias)
                out[alias] = {"architecture": m.arch, "registered_model": m.name, "version": m.version, "loaded": True}
            except HTTPException as error:
                out[alias] = {"loaded": False, "reason": error.detail}
        return out

    def is_test(value: str | None) -> bool:
        return (value or "").strip().lower() in ("1", "true", "yes")

    async def run_prediction(file: UploadFile, model: str | None, conf: float | None, test: bool = False):
        """Shared by /predict and /predict/image: validate, prepare, predict, log. Returns (body, upload bytes).
        Test traffic (header X-Test-Traffic: 1, sent by scripts/e2e_check.py) is answered normally but is not logged and not
        counted in the detection metrics, so it never shows up as drift."""
        request_id = uuid.uuid4().hex[:12]
        if file.content_type not in limits["allowed_types"]:
            service.metrics.rejected.labels("type").inc()
            raise HTTPException(415, detail=f"unsupported file type '{file.content_type}'; send one of {limits['allowed_types']}")
        data = await file.read(int(limits["max_upload_mb"] * 1024 * 1024) + 1)
        if len(data) > limits["max_upload_mb"] * 1024 * 1024:
            service.metrics.rejected.labels("size").inc()
            raise HTTPException(413, detail=f"the file is larger than {limits['max_upload_mb']} MB")
        loaded = service.get(model or settings["registry"]["default_alias"])
        try:
            preprocess.open_checked(data, limits["max_megapixels"], limits["min_side_px"])
            prepared = preprocess.prepare(data, data_cfg["processing"], data_cfg["letterbox"])
        except preprocess.ImageRejected as error:
            service.metrics.rejected.labels("image").inc()
            raise HTTPException(400, detail=str(error)) from error
        started = time.time()
        result = loaded.predict(prepared.image, conf)
        seconds = time.time() - started
        dx, dy = prepared.offset
        detections = [{**d, "box": [d["box"][0] + dx, d["box"][1] + dy, d["box"][2] + dx, d["box"][3] + dy]} for d in result["detections"]]
        used_conf = loaded.operating_confidence if conf is None else conf
        if not test:
            service.metrics.observe(loaded.arch, seconds, detections)
        (service.prediction_log.write if not test else lambda *_: None)({
            "request_id": request_id, "model": loaded.name, "version": loaded.version, "alias": loaded.alias, "architecture": loaded.arch,
            "confidence_used": used_conf, "image_sha256": PredictionLog.digest(data), "image_size": list(prepared.upright_size),
            "bars_cut": prepared.bars_cut, "seconds": round(seconds, 3), "unclassified_small": result["unclassified_small"],
            "detections": [{"label": d["label"], "score": round(d["score"], 4), "box": [round(v, 1) for v in d["box"]]} for d in detections]},
            data)
        body = {"request_id": request_id, "model": loaded.info() | {"validation": None, "test": None, "dataset": None, "caveats": None},
                "confidence_used": used_conf, "image": {"width": prepared.upright_size[0], "height": prepared.upright_size[1],
                                                        "black_bars_cut": prepared.bars_cut, "note": prepared.note},
                "seconds": round(seconds, 3), "count": len(detections), "unclassified_small": result["unclassified_small"],
                "detections": detections}
        if test:
            body["test_traffic"] = True
        return body, data

    @app.post("/predict", tags=["predict"], dependencies=[Depends(require_key)])
    async def predict(file: UploadFile = File(..., description="a JPEG, PNG, WEBP or BMP picture"),
                      model: str = Query(default=None, description="production (default) or challenger"),
                      conf: float = Query(default=None, ge=0.01, le=0.99, description="override the model's operating confidence"),
                      draw: bool = Query(default=False, description="also return the picture with the boxes drawn (base64 PNG, for programs)"),
                      x_test_traffic: str | None = Header(default=None, description="1 = a test picture: answered normally, but not logged and not counted by monitoring")):
        """JSON result. To look at the picture with boxes, use POST /predict/image."""
        body, data = await run_prediction(file, model, conf, is_test(x_test_traffic))
        if draw:
            upright = preprocess.load_upright_rgb(io.BytesIO(data))
            body["annotated_png_base64"] = base64.b64encode(draw_boxes(upright, body["detections"])).decode()
        return body

    @app.post("/predict/image", tags=["predict"], dependencies=[Depends(require_key)],
              responses={200: {"content": {"image/png": {}}, "description": "the picture with the signs boxed and labelled"}})
    async def predict_image(file: UploadFile = File(..., description="a JPEG, PNG, WEBP or BMP picture"),
                            model: str = Query(default=None, description="production (default) or challenger"),
                            conf: float = Query(default=None, ge=0.01, le=0.99, description="override the model's operating confidence"),
                            x_test_traffic: str | None = Header(default=None, description="1 = a test picture: not logged, not counted by monitoring")):
        """The uploaded picture with a box and label on every sign (Reflective teal-green, Non-Reflective orange-red). Shows as an image."""
        body, data = await run_prediction(file, model, conf, is_test(x_test_traffic))
        upright = preprocess.load_upright_rgb(io.BytesIO(data))
        headers = {"X-Request-Id": body["request_id"], "X-Sign-Count": str(body["count"]), "X-Seconds": str(body["seconds"])}
        return Response(draw_boxes(upright, body["detections"]), media_type="image/png", headers=headers)

    @app.post("/predict/batch", tags=["predict"], dependencies=[Depends(require_key)])
    async def predict_batch(files: list[UploadFile] = File(..., description="several JPEG, PNG, WEBP or BMP pictures"),
                            model: str = Query(default=None, description="production (default) or challenger"),
                            conf: float = Query(default=None, ge=0.01, le=0.99, description="override the model's operating confidence"),
                            x_test_traffic: str | None = Header(default=None, description="1 = test pictures: not logged, not counted by monitoring")):
        """One result per picture, in the order sent. A picture that cannot be used gets an error entry; the others are still predicted.
        The pictures are predicted one after the other, so keep batches modest (the limit is in configs/serving_config.yaml)."""
        biggest = int(limits.get("max_batch_files", 30))
        if len(files) > biggest:
            raise HTTPException(413, detail=f"at most {biggest} pictures per request; send the rest in another request")
        batch_id, started, results = uuid.uuid4().hex[:12], time.time(), []
        for upload in files:
            try:
                body, _ = await run_prediction(upload, model, conf, is_test(x_test_traffic))
                body.pop("model", None)
                results.append({"filename": upload.filename, "ok": True, **body})
            except HTTPException as error:
                results.append({"filename": upload.filename, "ok": False, "status": error.status_code, "error": error.detail})
        loaded = service.get(model or settings["registry"]["default_alias"])
        done = [r for r in results if r["ok"]]
        counts: dict[str, int] = {}
        for r in done:
            for d in r["detections"]:
                counts[d["label"]] = counts.get(d["label"], 0) + 1
        return {"batch_id": batch_id, "model": loaded.info() | {"validation": None, "test": None, "dataset": None, "caveats": None},
                "images": len(results), "failed": len(results) - len(done), "signs": sum(counts.values()), "signs_by_label": counts,
                "seconds": round(time.time() - started, 3), "results": results}

    @app.post("/reload", tags=["model"], dependencies=[Depends(require_key)])
    def reload(alias: str = Query(default=None)):
        """Fetch the version that holds the alias again (call it after a promotion)."""
        aliases = [alias] if alias else [settings["registry"]["default_alias"], *[a for a in service.models if a != settings["registry"]["default_alias"]]]
        done = {}
        for a in aliases:
            try:
                m = service.load(a)
                done[a] = {"architecture": m.arch, "version": m.version}
            except engine.ModelUnavailable as error:
                service.errors[a] = str(error)
                done[a] = {"error": str(error)}
        return done

    @app.get("/metrics", tags=["status"])
    def metrics():
        return Response(generate_latest(service.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
