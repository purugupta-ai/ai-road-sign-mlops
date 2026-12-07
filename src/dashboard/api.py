"""The dashboard's only door to the model: the prediction API."""
from __future__ import annotations

import os

import yaml

from src.validation.common import resolve


class ApiError(RuntimeError):
    """The API said no, or could not be reached; the text is meant to be shown to the person."""


def load_settings(path: str = "configs/dashboard_config.yaml") -> dict:
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


class ApiClient:
    def __init__(self, base_url: str, key: str = "", timeout: float = 120, session=None):
        self.base, self.key, self.timeout = base_url.rstrip("/"), key, timeout
        if session is None:
            import requests
            session = requests.Session()
        self.session = session

    @classmethod
    def from_settings(cls, settings: dict) -> "ApiClient":
        api = settings["api"]
        return cls(os.environ.get("ROAD_SIGN_API_URL") or api["url"], os.environ.get(api.get("key_env", ""), ""), api["timeout_seconds"])

    def _call(self, method: str, path: str, **kwargs):
        headers = {"X-API-Key": self.key} if self.key else {}
        try:
            response = getattr(self.session, method)(f"{self.base}{path}", headers=headers, timeout=self.timeout, **kwargs)
        except Exception as error:                                           # noqa: BLE001 - requests and httpx raise different classes
            raise ApiError(f"Cannot reach the prediction service at {self.base}. Start it with: python -m src.serving.run ({error.__class__.__name__})") from error
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:                                                # noqa: BLE001
                detail = response.text
            raise ApiError(f"{detail} (HTTP {response.status_code})")
        return response.json()

    def health(self) -> dict:
        return self._call("get", "/health")

    def ready(self) -> dict:
        return self._call("get", "/ready")

    def models(self) -> dict:
        return self._call("get", "/models")

    def model(self, alias: str | None = None) -> dict:
        return self._call("get", "/model", params={"model": alias} if alias else None)

    def predict(self, data: bytes, filename: str, content_type: str, model: str | None = None, conf: float | None = None) -> dict:
        params = {k: v for k, v in {"model": model, "conf": conf}.items() if v is not None}
        return self._call("post", "/predict", params=params, files={"file": (filename, data, content_type)})

    def predict_batch(self, items: list[tuple[str, bytes, str]], model: str | None = None, conf: float | None = None) -> dict:
        params = {k: v for k, v in {"model": model, "conf": conf}.items() if v is not None}
        return self._call("post", "/predict/batch", params=params, files=[("files", (n, d, t)) for n, d, t in items])
