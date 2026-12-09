"""End-to-end check of the running stack: one command that says which part of the pipeline works and which does not.

    python scripts/e2e_check.py                      # everything that is running
    python scripts/e2e_check.py --require-all        # a stopped group counts as a failure, not as "skipped"
    python scripts/e2e_check.py --image some.jpg     # use your own picture for the prediction tests

It only talks to the services over HTTP (and reads a few files). The test pictures carry the header X-Test-Traffic: 1,
so the API answers them but does not log them or count them in the metrics: they never show up as drift. The exit code is 0 when nothing failed.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_URLS = {
    "api": "http://127.0.0.1:8000", "dashboard": "http://127.0.0.1:8501", "mlflow": "http://127.0.0.1:5000",
    "prefect": "http://127.0.0.1:4200", "prometheus": "http://127.0.0.1:9090", "alertmanager": "http://127.0.0.1:9094",
    "grafana": "http://127.0.0.1:3000", "pushgateway": "http://127.0.0.1:9091",
}
EXPECTED_DEPLOYMENTS = {"full-pipeline", "weekly-check", "data", "compare", "tune-imgsz", "monitoring-check", "register"}
MODEL_NAMES = {"production": "road-sign-arch1-yolo26s", "challenger": "road-sign-arch2-two-stage"}
GROUP = {"api": "core", "dashboard": "core", "mlflow": "mlops", "prefect": "mlops",
         "prometheus": "monitoring", "alertmanager": "monitoring", "grafana": "monitoring", "pushgateway": "monitoring"}


@dataclass
class Result:
    group: str
    name: str
    status: str          # PASS, FAIL or SKIP
    detail: str = ""


class Unreachable(Exception):
    """The service did not answer at all (usually: its group is not started)."""


def http(method: str, url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 60.0) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
        raise Unreachable(str(getattr(error, "reason", error))) from error


def multipart(files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    """files = [(field, filename, content)] as a multipart/form-data body (JPEG pictures)."""
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for field, filename, content in files:
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n".encode())
        body.write(content + b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def sample_picture() -> bytes:
    """A plain test picture (no real sign in it): the check is about the service answering correctly, not about accuracy."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (640, 480), (120, 150, 190))
    draw = ImageDraw.Draw(image)
    draw.rectangle([250, 120, 390, 260], fill=(230, 230, 235), outline=(20, 20, 20), width=6)
    draw.rectangle([300, 260, 340, 420], fill=(90, 90, 90))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def json_of(body: bytes):
    return json.loads(body.decode("utf-8"))


class Checker:
    def __init__(self, urls: dict, request=http, picture: bytes | None = None, root: Path = ROOT, require_all: bool = False):
        self.urls, self.request, self.picture, self.root, self.require_all = urls, request, picture, root, require_all
        self.results: list[Result] = []
        self.down: set[str] = set()

    # --- helpers
    def add(self, service: str, name: str, ok: bool, detail: str = "") -> None:
        self.results.append(Result(GROUP[service], f"{service}: {name}", "PASS" if ok else "FAIL", detail))

    def call(self, service: str, method: str, path: str, **kwargs):
        """Returns (status, body) or None when the service is not reachable (recorded once per service)."""
        if service in self.down:
            return None
        try:
            return self.request(method, self.urls[service] + path, **kwargs)
        except Unreachable as error:
            self.down.add(service)
            state = "FAIL" if (self.require_all or GROUP[service] == "core") else "SKIP"
            hint = f"did not answer ({error}); if it is still starting, wait a minute and run the check again; otherwise start it with: docker compose " + ("" if GROUP[service] == "core" else f"--profile {GROUP[service]} ") + "up -d"
            self.results.append(Result(GROUP[service], f"{service}: reachable", state, hint))
            return None

    def call_pair(self, service: str, method: str, path: str, **kwargs):
        """Like call, but always returns (status, body): (None, b"") when the service did not answer, so a slow answer cannot crash the check."""
        answer = self.call(service, method, path, **kwargs)
        return answer if answer is not None else (None, b"")

    def get_json(self, service: str, path: str):
        answer = self.call(service, "GET", path)
        if answer is None:
            return None, None
        status, body = answer
        try:
            return status, json_of(body)
        except (ValueError, UnicodeDecodeError):
            return status, None

    # --- the services
    def api(self) -> None:
        status, body = self.get_json("api", "/health")
        if status is None:
            return
        self.add("api", "health", status == 200 and (body or {}).get("status") == "alive", f"HTTP {status}")
        status, body = self.get_json("api", "/ready")
        self.add("api", "a model is loaded (ready)", status == 200, "" if status == 200 else str((body or {}).get("detail", f"HTTP {status}")))
        status, models = self.get_json("api", "/models")
        loaded = {a: m for a, m in (models or {}).items() if m.get("loaded")}
        self.add("api", "production and challenger are both loaded", set(loaded) >= {"production", "challenger"},
                 ", ".join(f"{a}: {m.get('registered_model')} v{m.get('version')}" for a, m in loaded.items()) or "none loaded")
        if self.picture is None or not loaded:
            return
        for alias in ("production", "challenger"):
            if alias not in loaded:
                continue
            payload, content_type = multipart([("file", "check.jpg", self.picture)])
            status, raw = self.call_pair("api", "POST", f"/predict?model={alias}", data=payload, headers={"Content-Type": content_type, "X-Test-Traffic": "1"}, timeout=300)
            try:
                answer = json_of(raw)
            except (ValueError, UnicodeDecodeError):
                answer = {}
            self.add("api", f"{alias}: /predict answers", status == 200 and isinstance(answer.get("detections"), list),
                     f"{answer.get('count', '?')} signs in {answer.get('seconds', '?')} s" if status == 200 else f"HTTP {status}: {answer.get('detail', '')}")
        payload, content_type = multipart([("file", "check.jpg", self.picture)])
        status, raw = self.call_pair("api", "POST", "/predict/image", data=payload, headers={"Content-Type": content_type, "X-Test-Traffic": "1"}, timeout=300)
        self.add("api", "/predict/image returns a picture", status == 200 and raw[:8] == b"\x89PNG\r\n\x1a\n", f"HTTP {status}")
        payload, content_type = multipart([("files", "a.jpg", self.picture), ("files", "b.jpg", self.picture)])
        status, raw = self.call_pair("api", "POST", "/predict/batch", data=payload, headers={"Content-Type": content_type, "X-Test-Traffic": "1"}, timeout=300)
        try:
            batch = json_of(raw)
        except (ValueError, UnicodeDecodeError):
            batch = {}
        self.add("api", "/predict/batch handles two pictures", status == 200 and batch.get("images") == 2 and batch.get("failed") == 0, f"HTTP {status}")
        status, raw = self.call_pair("api", "GET", "/metrics")
        self.add("api", "/metrics is served", status == 200 and (b"roadsign_detections_total" in raw or b"roadsign_predict_seconds" in raw), f"HTTP {status}")

    def dashboard(self) -> None:
        answer = self.call("dashboard", "GET", "/_stcore/health")
        if answer:
            self.add("dashboard", "health", answer[0] == 200 and answer[1].strip() == b"ok", f"HTTP {answer[0]}")

    def mlflow(self) -> None:
        answer = self.call("mlflow", "GET", "/health")
        if not answer:
            return
        self.add("mlflow", "health", answer[0] == 200, f"HTTP {answer[0]}")
        for alias, name in MODEL_NAMES.items():
            status, body = self.get_json("mlflow", f"/api/2.0/mlflow/registered-models/get?name={name}")
            model = (body or {}).get("registered_model", {})
            aliases = {a.get("alias") for a in model.get("aliases", [])}
            self.add("mlflow", f"registry has {name} with the alias '{alias}'", status == 200 and alias in aliases,
                     f"aliases: {sorted(aliases) or 'none'}" if status == 200 else f"HTTP {status}")

    def prefect(self) -> None:
        answer = self.call("prefect", "GET", "/api/health")
        if not answer:
            return
        self.add("prefect", "health", answer[0] == 200 and answer[1].strip() == b"true", f"HTTP {answer[0]}")
        status, raw = self.call("prefect", "POST", "/api/deployments/filter", data=b"{}", headers={"Content-Type": "application/json"})
        try:
            names = {d["name"] for d in json_of(raw)}
        except (ValueError, UnicodeDecodeError, TypeError, KeyError):
            names = set()
        missing = sorted(EXPECTED_DEPLOYMENTS - names)
        if not missing:
            self.add("prefect", "the Run buttons (deployments) are published", True, f"{len(EXPECTED_DEPLOYMENTS)} deployments")
        else:
            state = "FAIL" if self.require_all else "SKIP"
            self.results.append(Result("mlops", "prefect: the Run buttons (deployments) are published", state,
                                       f"missing: {', '.join(missing)}; start the pipeline worker: python -m src.orchestration.worker start"))
        try:
            fresh = time.time() - float((self.root / "runs" / "deployments_heartbeat.txt").read_text(encoding="utf-8")) < 90
        except (OSError, ValueError):
            fresh = False
        state = "PASS" if fresh else ("FAIL" if self.require_all else "SKIP")
        self.results.append(Result("mlops", "pipeline worker: running (it runs the buttons and the schedules)", state, "" if fresh else "python -m src.orchestration.worker start"))

    def prometheus(self) -> None:
        answer = self.call("prometheus", "GET", "/-/ready")
        if not answer:
            return
        self.add("prometheus", "ready", answer[0] == 200, f"HTTP {answer[0]}")
        status, body = self.get_json("prometheus", "/api/v1/targets")
        targets = ((body or {}).get("data") or {}).get("activeTargets", [])
        health = {t["labels"].get("job"): t["health"] for t in targets}
        self.add("prometheus", "it collects from the API and the Pushgateway", health.get("road-sign-api") == "up" and health.get("pushgateway") == "up",
                 ", ".join(f"{j}: {h}" for j, h in sorted(health.items())) or "no targets")
        status, body = self.get_json("prometheus", "/api/v1/rules")
        rules = sum(len(g.get("rules", [])) for g in ((body or {}).get("data") or {}).get("groups", []))
        self.add("prometheus", "alert rules are loaded", rules >= 5, f"{rules} rules")

    def alertmanager(self) -> None:
        answer = self.call("alertmanager", "GET", "/-/healthy")
        if answer:
            self.add("alertmanager", "healthy", answer[0] == 200, f"HTTP {answer[0]}")

    def grafana(self) -> None:
        status, body = self.get_json("grafana", "/api/health")
        if status is not None:
            self.add("grafana", "health", status == 200 and (body or {}).get("database") == "ok", f"HTTP {status}")

    def pushgateway(self) -> None:
        answer = self.call("pushgateway", "GET", "/metrics")
        if not answer:
            return
        has = b"roadsign_drift_status" in answer[1]
        if has:
            self.add("pushgateway", "holds the last monitoring result", True, "roadsign_drift_status present")
        else:
            self.results.append(Result("monitoring", "pushgateway: holds the last monitoring result", "SKIP", "no monitoring check pushed yet: python -m src.monitoring.run"))

    def files(self) -> None:
        def result(name: str, ok: bool, detail: str, optional: bool = False) -> None:
            self.results.append(Result("files", name, "PASS" if ok else ("SKIP" if optional else "FAIL"), detail))
        bundle = self.root / "runs" / "serving_cache" / "aliases.json"
        result("the exported model bundle exists", bundle.is_file(), str(bundle) if bundle.is_file() else "run: python -m src.serving.run --export-bundle")
        logs = sorted((self.root / "logs" / "predictions").glob("predictions_*.jsonl")) if (self.root / "logs" / "predictions").is_dir() else []
        recent = bool(logs) and time.time() - logs[-1].stat().st_mtime < 3600
        result("the API writes prediction logs", bool(logs), logs[-1].name if logs else "no log file yet", optional=True)
        result("the prediction log is being updated (last hour)", recent, "", optional=True)
        try:
            import yaml
            dest = Path(yaml.safe_load((self.root / "configs" / "backup_config.yaml").read_text(encoding="utf-8"))["destination"])
            age = (time.time() - (dest / "last_backup.json").stat().st_mtime) / 86400
            result("a backup was made in the last 14 days", age < 14, f"{age:.1f} days ago" if age < 14 else f"{age:.0f} days ago: run .\\scripts\\backup.ps1", optional=True)
        except (OSError, ValueError, KeyError, ImportError):
            result("a backup was made in the last 14 days", False, "no backup yet (or its drive is not connected): run .\\scripts\\backup.ps1", optional=True)
        reports = sorted((self.root / "artifacts" / "monitoring" / "reports").glob("*/monitoring_report.md")) if (self.root / "artifacts" / "monitoring" / "reports").is_dir() else []
        result("a monitoring report exists", bool(reports), reports[-1].parent.name if reports else "run: python -m src.monitoring.run", optional=True)

    def run(self) -> list[Result]:
        for step in (self.api, self.dashboard, self.mlflow, self.prefect, self.prometheus, self.alertmanager, self.grafana, self.pushgateway, self.files):
            step()
        return self.results


def render(results: list[Result]) -> str:
    width = max(len(r.name) for r in results)
    lines = [f"{r.status:<5} {r.name:<{width}}  {r.detail}".rstrip() for r in results]
    counts = {s: sum(r.status == s for r in results) for s in ("PASS", "FAIL", "SKIP")}
    lines.append("")
    lines.append(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end check of the running stack")
    parser.add_argument("--require-all", action="store_true", help="a group that is not running counts as a failure")
    parser.add_argument("--image", help="a picture to use for the prediction tests")
    args = parser.parse_args(argv)
    picture = Path(args.image).read_bytes() if args.image else sample_picture()
    results = Checker(DEFAULT_URLS, picture=picture, require_all=args.require_all).run()
    print(render(results))
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
