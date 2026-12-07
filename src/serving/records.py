"""Prediction log (one JSON line per request) and Prometheus metrics. Phase 13 monitoring reads both."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class PredictionLog:
    """Appends one line per prediction to <dir>/predictions_YYYY-MM-DD.jsonl. Pictures are stored only when asked."""

    def __init__(self, folder: Path, save_images: bool = False):
        self.folder, self.save_images, self._lock = Path(folder), save_images, threading.Lock()

    def write(self, record: dict, image_bytes: bytes | None = None) -> None:
        now = datetime.now(timezone.utc)
        record = {"time_utc": now.isoformat(timespec="seconds"), **record}
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            if self.save_images and image_bytes is not None:
                images = self.folder / "images"
                images.mkdir(exist_ok=True)
                (images / f"{record['image_sha256'][:16]}.img").write_bytes(image_bytes)
            with open(self.folder / f"predictions_{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    @staticmethod
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()


class Metrics:
    """One registry per app, so tests can build many apps without clashing names."""

    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("roadsign_requests_total", "HTTP requests", ["endpoint", "status"], registry=self.registry)
        self.latency = Histogram("roadsign_predict_seconds", "Time to predict one picture", ["architecture"], registry=self.registry,
                                 buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
        self.detections = Counter("roadsign_detections_total", "Signs found", ["architecture", "label"], registry=self.registry)
        self.confidence = Histogram("roadsign_detection_confidence", "Score of every sign found", ["architecture"], registry=self.registry,
                                    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
        self.empty = Counter("roadsign_pictures_without_signs_total", "Pictures where nothing was found", ["architecture"], registry=self.registry)
        self.rejected = Counter("roadsign_rejected_uploads_total", "Uploads refused", ["reason"], registry=self.registry)
        self.model = Gauge("roadsign_model_info", "The model that is serving (value 1)", ["alias", "architecture", "version"], registry=self.registry)

    def observe(self, arch: str, seconds: float, detections: list[dict]) -> None:
        self.latency.labels(arch).observe(seconds)
        if not detections:
            self.empty.labels(arch).inc()
        for d in detections:
            self.detections.labels(arch, d["label"]).inc()
            self.confidence.labels(arch).observe(d["score"])
