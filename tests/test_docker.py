import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from src.registry.hashing import file_sha256
from src.serving import engine, run
from src.serving.app import create_app, load_settings
from tests.test_serving import DATA_CFG, jpeg

ROOT = Path(__file__).resolve().parents[1]


# ---- the bundle: a folder the service reads without any MLflow registry
def make_bundle(root: Path, with_challenger=True):
    entries = {"production": {"arch": "arch1", "name": "road-sign-arch1-yolo26s", "version": 2}}
    if with_challenger:
        entries["challenger"] = {"arch": "arch2", "name": "road-sign-arch2-two-stage", "version": 1}
    for entry in entries.values():
        folder = engine.cached_folder(root, entry["name"], entry["version"])
        folder.mkdir(parents=True)
        (folder / "detector.pt").write_bytes(b"weights")
        card = {"operating_confidence": 0.5, "files": {"detector.pt": {"sha256": file_sha256(folder / "detector.pt"), "bytes": 7}}, "detector_imgsz": 640}
        (folder / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    engine.write_bundle_aliases(root, entries)
    return entries


@pytest.fixture
def stub_predictor(monkeypatch):
    def build(arch, folder, card, device, processing):
        return lambda image, conf: {"detections": [{"label": "Non-Reflective", "score": 0.9, "box": [1, 1, 20, 20], "class_id": 1}], "unclassified_small": 0}
    monkeypatch.setattr(engine, "build_predict_fn", build)


def test_a_bundle_model_loads_with_its_version_and_alias(tmp_path, stub_predictor):
    make_bundle(tmp_path)
    model = engine.load_from_bundle(tmp_path, "production", "cpu", DATA_CFG["processing"])
    assert (model.arch, model.name, model.version, model.alias) == ("arch1", "road-sign-arch1-yolo26s", 2, "production")


def test_a_bundle_problem_is_explained(tmp_path, stub_predictor):
    with pytest.raises(engine.ModelUnavailable, match="export the bundle first"):
        engine.load_from_bundle(tmp_path, "production", "cpu", DATA_CFG["processing"])
    make_bundle(tmp_path, with_challenger=False)
    with pytest.raises(engine.ModelUnavailable, match="no model for the alias 'challenger'"):
        engine.load_from_bundle(tmp_path, "challenger", "cpu", DATA_CFG["processing"])
    (engine.cached_folder(tmp_path, "road-sign-arch1-yolo26s", 2) / "detector.pt").write_bytes(b"tampered")
    with pytest.raises(engine.ModelUnavailable, match="checksum"):
        engine.load_from_bundle(tmp_path, "production", "cpu", DATA_CFG["processing"])


def docker_settings(cache: Path, tmp_path: Path) -> dict:
    s = yaml.safe_load((ROOT / "configs/serving_docker.yaml").read_text(encoding="utf-8"))
    s["registry"]["cache_dir"] = str(cache)
    s["prediction_log"]["dir"] = str(tmp_path / "logs")
    return s


def test_the_service_runs_from_a_bundle_without_a_registry(tmp_path, stub_predictor):
    cache = tmp_path / "models"
    make_bundle(cache)
    with TestClient(create_app(docker_settings(cache, tmp_path), DATA_CFG)) as http:
        assert http.get("/ready").json()["model"]["version"] == 2
        assert http.get("/models").json()["challenger"]["loaded"] is True
        answer = http.post("/predict", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
        assert answer.status_code == 200 and answer.json()["count"] == 1
        assert http.post("/predict/batch", files=[("files", ("a.jpg", jpeg(), "image/jpeg"))] * 2).json()["signs"] == 2


def test_export_bundle_writes_every_served_alias(tmp_path, monkeypatch, capsys):
    from src.serving.app import create_app as real_create

    class Model:
        def __init__(self, arch, name, version):
            self.arch, self.name, self.version = arch, name, version

    class Service:
        def get(self, alias):
            if alias == "challenger":
                raise RuntimeError("no challenger")
            return Model("arch1", "road-sign-arch1-yolo26s", 3)
    monkeypatch.setattr(run, "create_app", lambda settings: type("A", (), {"state": type("S", (), {"service": Service()})()})())
    settings = load_settings()
    settings["registry"]["cache_dir"] = str(tmp_path / "bundle")
    assert run.export_bundle(settings) == 0
    assert json.loads((tmp_path / "bundle" / "aliases.json").read_text()) == {"production": {"arch": "arch1", "name": "road-sign-arch1-yolo26s", "version": 3}}
    assert "challenger: not exported" in capsys.readouterr().out
    monkeypatch.setattr(run, "create_app", lambda settings: type("A", (), {"state": type("S", (), {"service": type("X", (), {"get": lambda self, a: 1 / 0})()})()})())
    assert run.export_bundle(settings) == 1 and real_create


def test_the_api_does_not_need_mlflow_to_start():
    """The Docker image has no MLflow: importing the service must not pull it in."""
    import subprocess
    import sys
    code = "import sys; import src.serving.app; sys.exit(1 if 'mlflow' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True).returncode == 0


# ---- the Docker files (checked as text: a real build needs Docker)
def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= keys(v, f"{prefix}{k}.")
    return out


def test_docker_settings_have_the_same_keys_as_the_normal_settings():
    normal = yaml.safe_load(read("configs/serving_config.yaml"))
    docker = yaml.safe_load(read("configs/serving_docker.yaml"))
    assert keys(normal) | {"registry.source"} == keys(docker)
    assert docker["registry"]["source"] == "bundle" and docker["server"]["host"] == "0.0.0.0"


def test_images_copy_only_what_they_need_and_run_as_a_normal_user():
    for name in ("docker/Dockerfile.api", "docker/Dockerfile.dashboard"):
        text = read(name)
        assert not re.search(r"^COPY\s+\.\s", text, re.M), "never copy the whole project"
        assert re.search(r"^USER\s+app", text, re.M) and "HEALTHCHECK" in text
        assert not re.search(r"COPY\s+(data|runs|mlruns|artifacts)\b", text)
    api = read("docker/Dockerfile.api")
    assert "download.pytorch.org/whl/cpu" in api and "ROAD_SIGN_SERVING_CONFIG=configs/serving_docker.yaml" in api


def test_the_image_pins_the_same_torch_as_the_project():
    pins = dict(re.findall(r"^(torch|torchvision)==([\d.]+)", read("requirements-model.txt"), re.M))
    api = read("docker/Dockerfile.api")
    assert f"torch=={pins['torch']}" in api and f"torchvision=={pins['torchvision']}" in api
    docker_reqs, serve = read("requirements-docker-api.txt"), read("requirements-serve.txt")
    for package in ("fastapi", "uvicorn", "python-multipart", "prometheus-client"):
        assert re.search(rf"^{package}==([\d.]+)", docker_reqs, re.M).group(1) == re.search(rf"^{package}==([\d.]+)", serve, re.M).group(1)
    assert re.search(r"^ultralytics==([\d.]+)", docker_reqs, re.M).group(1) == re.search(r"^ultralytics==([\d.]+)", read("requirements-model.txt"), re.M).group(1)


def test_compose_is_sized_and_locked_down_for_a_small_laptop():
    compose = yaml.safe_load(read("docker-compose.yml"))
    for name, service in compose["services"].items():
        assert all(p.startswith("127.0.0.1:") for p in service["ports"]), f"{name} must only listen on this computer"
        assert service["mem_limit"] and "no-new-privileges:true" in service["security_opt"], name
    for name in ("api", "dashboard"):
        assert compose["services"][name]["cpus"] and "ALL" in compose["services"][name]["cap_drop"]
    api = compose["services"]["api"]
    assert "./runs/serving_cache:/models:ro" in api["volumes"] and api["read_only"] is True
    assert compose["services"]["dashboard"]["depends_on"]["api"]["condition"] == "service_healthy"
    health = compose["services"]["api"]["healthcheck"]
    assert int(health["start_period"].rstrip("s")) >= 300 and int(health["timeout"].rstrip("s")) >= 10
    assert compose["services"]["dashboard"]["environment"]["ROAD_SIGN_API_URL"] == "http://api:8000"


def test_every_mlops_function_is_a_service_in_a_profile_and_all_of_them_fit_in_memory():
    compose = yaml.safe_load(read("docker-compose.yml"))
    groups = {}
    for name, service in compose["services"].items():
        for profile in service.get("profiles", ["core"]):
            groups.setdefault(profile, {})[name] = service
    assert set(groups) == {"core", "monitoring", "mlops"}
    assert set(groups["monitoring"]) == {"prometheus", "alertmanager", "pushgateway", "grafana"} and set(groups["mlops"]) == {"mlflow", "prefect"}

    def megabytes(value):
        return float(value[:-1]) * (1024 if value[-1] == "g" else 1)
    totals = {g: sum(megabytes(s["mem_limit"]) for s in services.values()) for g, services in groups.items()}
    assert totals["monitoring"] <= 1024 and totals["mlops"] <= 1450 and totals["core"] <= 2900, totals
    for name, service in compose["services"].items():
        for image_version in [service.get("image", "")]:
            assert ":latest" not in image_version, f"{name}: pin the image version"


def test_prometheus_alerts_and_the_grafana_dashboard_only_use_metrics_that_exist():
    from src.monitoring import metrics_push
    from src.serving.records import Metrics
    known = set()
    for registry in (Metrics().registry, metrics_push.build_registry({"status": "ok", "share_drifted": 0, "n_current": 0, "features": {"a": {"psi": 0.1}}},
                                                                     {"recommend_retrain": False}, 0)):
        for family in registry.collect():
            known.add(family.name)
            known |= {"counter": {family.name + "_total"}, "histogram": {family.name + suffix for suffix in ("_bucket", "_count", "_sum")}}.get(family.type, set())
    known.add("up")
    alerts = read("docker/monitoring/alerts.yml")
    dashboard = read("docker/monitoring/grafana/dashboards/road-sign.json")
    used = set(re.findall(r"\broadsign_[a-z_]+", alerts + dashboard))
    missing = {m for m in used if m not in known}
    assert not missing, f"alerts or dashboard use metrics nothing produces: {missing}"
    rules = yaml.safe_load(alerts)
    names = [r["alert"] for g in rules["groups"] for r in g["rules"]]
    assert {"ApiDown", "DriftDetected", "RetrainingWaitingForApproval", "MonitoringNotRunning"} <= set(names) and len(names) == len(set(names))
    assert all(r["labels"]["severity"] in ("warning", "critical") and r["annotations"]["summary"] for g in rules["groups"] for r in g["rules"])


def test_monitoring_files_are_valid_and_wired_together():
    prometheus = yaml.safe_load(read("docker/monitoring/prometheus.yml"))
    assert {j["job_name"] for j in prometheus["scrape_configs"]} == {"road-sign-api", "pushgateway"}
    assert prometheus["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]
    alertmanager = yaml.safe_load(read("docker/monitoring/alertmanager.yml"))
    assert alertmanager["route"]["receiver"] in {r["name"] for r in alertmanager["receivers"]}
    dashboard = json.loads(read("docker/monitoring/grafana/dashboards/road-sign.json"))
    assert dashboard["uid"] and len(dashboard["panels"]) >= 10 and len({p["id"] for p in dashboard["panels"]}) == len(dashboard["panels"])
    datasource = yaml.safe_load(read("docker/monitoring/grafana/provisioning/datasources/prometheus.yml"))["datasources"][0]
    assert all(t["datasource"]["uid"] == datasource["uid"] for p in dashboard["panels"] for t in p["targets"])
    assert "password" not in read("docker/monitoring/alertmanager.yml").lower().replace("auth_password_file", "").replace("smtp_password", "").replace("app password", "").replace("password here", "")


def test_secrets_and_data_never_enter_an_image():
    ignored = {line.strip() for line in read(".dockerignore").splitlines() if line.strip() and not line.startswith("#")}
    assert {".env", "kaggle.json", "data", "runs", "mlruns", ".git", ".venv", "artifacts"} <= ignored
