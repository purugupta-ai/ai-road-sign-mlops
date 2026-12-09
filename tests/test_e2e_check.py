import json

from scripts import e2e_check as e2e

URLS = e2e.DEFAULT_URLS
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def fake_stack(down=(), broken=None):
    """A stand-in for the real services: maps url to an answer, raises Unreachable for services that are 'down'."""
    broken = broken or {}

    def request(method, url, data=None, headers=None, timeout=0):
        for service in down:
            if url.startswith(URLS[service]):
                raise e2e.Unreachable("connection refused")
        if url in broken:
            return broken[url]
        path = url.split("/", 3)[3]
        path = "/" + path
        table = {
            ("api", "GET", "/health"): (200, {"status": "alive"}),
            ("api", "GET", "/ready"): (200, {"status": "ready"}),
            ("api", "GET", "/models"): (200, {"production": {"loaded": True, "registered_model": "m1", "version": "1"},
                                              "challenger": {"loaded": True, "registered_model": "m2", "version": "1"}}),
            ("api", "POST", "/predict"): (200, {"detections": [], "count": 0, "seconds": 0.1}),
            ("api", "POST", "/predict/batch"): (200, {"images": 2, "failed": 0}),
            ("api", "GET", "/metrics"): (200, "roadsign_predict_seconds_count 3"),
            ("mlflow", "GET", "/health"): (200, "OK"),
            ("prefect", "GET", "/api/health"): (200, "true"),
            ("prefect", "POST", "/api/deployments/filter"): (200, [{"name": n} for n in sorted(e2e.EXPECTED_DEPLOYMENTS)]),
            ("prometheus", "GET", "/-/ready"): (200, "ready"),
            ("prometheus", "GET", "/api/v1/targets"): (200, {"data": {"activeTargets": [
                {"labels": {"job": "road-sign-api"}, "health": "up"}, {"labels": {"job": "pushgateway"}, "health": "up"}]}}),
            ("prometheus", "GET", "/api/v1/rules"): (200, {"data": {"groups": [{"rules": [1, 2, 3, 4, 5, 6]}]}}),
            ("alertmanager", "GET", "/-/healthy"): (200, "OK"),
            ("grafana", "GET", "/api/health"): (200, {"database": "ok"}),
            ("pushgateway", "GET", "/metrics"): (200, "roadsign_drift_status 2"),
            ("dashboard", "GET", "/_stcore/health"): (200, "ok"),
        }
        service = next(s for s, base in URLS.items() if url.startswith(base))
        route = path.split("?")[0]
        if service == "mlflow" and route.endswith("registered-models/get"):
            name = url.split("name=")[1]
            alias = "production" if "arch1" in name else "challenger"
            return 200, json.dumps({"registered_model": {"aliases": [{"alias": alias, "version": "1"}]}}).encode()
        if service == "api" and route == "/predict/image":
            return 200, PNG
        status, body = table[(service, method, route)]
        return status, (json.dumps(body) if isinstance(body, (dict, list)) else body).encode()
    return request


def run(tmp_path, down=(), broken=None, require_all=False, worker=True):
    (tmp_path / "runs" / "serving_cache").mkdir(parents=True)
    (tmp_path / "runs" / "serving_cache" / "aliases.json").write_text("{}")
    if worker:
        (tmp_path / "runs" / "deployments_heartbeat.txt").write_text(str(__import__("time").time()))
    return e2e.Checker(URLS, request=fake_stack(down, broken), picture=b"jpeg", root=tmp_path, require_all=require_all).run()


def by_name(results):
    return {r.name: r for r in results}


def test_everything_running_passes(tmp_path):
    results = run(tmp_path)
    failed = [r for r in results if r.status == "FAIL"]
    assert not failed, failed
    names = by_name(results)
    assert names["api: /predict/image returns a picture"].status == "PASS"
    assert names["mlflow: registry has road-sign-arch1-yolo26s with the alias 'production'"].status == "PASS"


def test_a_stopped_optional_group_is_skipped_not_failed(tmp_path):
    results = run(tmp_path, down=("grafana", "prometheus", "alertmanager", "pushgateway"))
    skipped = {r.name for r in results if r.status == "SKIP"}
    assert {"grafana: reachable", "prometheus: reachable", "alertmanager: reachable", "pushgateway: reachable"} <= skipped
    assert not [r for r in results if r.status == "FAIL"]
    assert "--profile monitoring" in by_name(results)["grafana: reachable"].detail


def test_require_all_turns_a_stopped_group_into_a_failure(tmp_path):
    results = run(tmp_path, down=("mlflow",), require_all=True)
    assert by_name(results)["mlflow: reachable"].status == "FAIL"


def test_a_stopped_api_is_always_a_failure(tmp_path):
    results = run(tmp_path, down=("api",))
    assert by_name(results)["api: reachable"].status == "FAIL"


def test_a_model_without_its_alias_fails(tmp_path):
    url = URLS["mlflow"] + "/api/2.0/mlflow/registered-models/get?name=road-sign-arch1-yolo26s"
    results = run(tmp_path, broken={url: (200, json.dumps({"registered_model": {"aliases": []}}).encode())})
    assert by_name(results)["mlflow: registry has road-sign-arch1-yolo26s with the alias 'production'"].status == "FAIL"


def test_not_ready_api_is_reported_with_the_reason(tmp_path):
    results = run(tmp_path, broken={URLS["api"] + "/ready": (503, json.dumps({"detail": "export the bundle first"}).encode())})
    ready = by_name(results)["api: a model is loaded (ready)"]
    assert ready.status == "FAIL" and "export the bundle" in ready.detail


def test_prometheus_target_down_fails(tmp_path):
    body = {"data": {"activeTargets": [{"labels": {"job": "road-sign-api"}, "health": "down"}, {"labels": {"job": "pushgateway"}, "health": "up"}]}}
    results = run(tmp_path, broken={URLS["prometheus"] + "/api/v1/targets": (200, json.dumps(body).encode())})
    assert by_name(results)["prometheus: it collects from the API and the Pushgateway"].status == "FAIL"


def test_missing_bundle_fails_and_report_renders(tmp_path):
    results = e2e.Checker(URLS, request=fake_stack(), picture=None, root=tmp_path).run()
    assert by_name(results)["the exported model bundle exists"].status == "FAIL"
    text = e2e.render(results)
    assert "failed" in text and "passed" in text


def test_multipart_body_has_each_file():
    body, content_type = e2e.multipart([("files", "a.jpg", b"AAA"), ("files", "b.jpg", b"BBB")])
    boundary = content_type.split("boundary=")[1].encode()
    assert body.count(b"--" + boundary) == 3 and b"AAA" in body and b"BBB" in body


def test_the_sample_picture_is_a_valid_jpeg():
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(e2e.sample_picture())).size == (640, 480)


def test_every_prediction_the_check_sends_is_marked_as_test_traffic(tmp_path):
    seen = []
    stack = fake_stack()

    def recording(method, url, data=None, headers=None, timeout=0):
        if method == "POST" and "/api/" not in url:                      # only the picture uploads to the API
            seen.append((url, (headers or {}).get("X-Test-Traffic")))
        return stack(method, url, data=data, headers=headers, timeout=timeout)
    (tmp_path / "runs" / "serving_cache").mkdir(parents=True)
    e2e.Checker(URLS, request=recording, picture=b"jpeg", root=tmp_path).run()
    assert len(seen) == 4 and all(flag == "1" for _, flag in seen), seen


def test_the_check_reports_missing_run_buttons_and_a_stopped_worker(tmp_path):
    url = URLS["prefect"] + "/api/deployments/filter"
    results = run(tmp_path, broken={url: (200, json.dumps([{"name": "data"}]).encode())}, worker=False)
    names = by_name(results)
    buttons = names["prefect: the Run buttons (deployments) are published"]
    assert buttons.status == "SKIP" and "full-pipeline" in buttons.detail and "worker start" in buttons.detail
    assert names["pipeline worker: running (it runs the buttons and the schedules)"].status == "SKIP"
    other = tmp_path / "strict"
    other.mkdir()
    strict = by_name(run(other, broken={url: (200, b"[]")}, worker=False, require_all=True))
    assert strict["pipeline worker: running (it runs the buttons and the schedules)"].status == "FAIL"


def test_a_prediction_that_never_answers_is_reported_without_crashing(tmp_path):
    base = fake_stack()

    def slow(method, url, data=None, headers=None, timeout=0):
        if method == "POST" and "/predict" in url:
            raise e2e.Unreachable("timed out")
        return base(method, url, data=data, headers=headers, timeout=timeout)
    (tmp_path / "runs" / "serving_cache").mkdir(parents=True)
    results = e2e.Checker(URLS, request=slow, picture=b"jpeg", root=tmp_path).run()
    assert by_name(results)["api: reachable"].status == "FAIL"
    assert by_name(results)["dashboard: health"].status == "PASS"           # the rest of the stack is still checked


def test_predictions_are_given_five_minutes_to_answer(tmp_path):
    timeouts = []
    base = fake_stack()

    def recording(method, url, data=None, headers=None, timeout=0):
        if method == "POST" and "/predict" in url:
            timeouts.append(timeout)
        return base(method, url, data=data, headers=headers, timeout=timeout)
    (tmp_path / "runs" / "serving_cache").mkdir(parents=True)
    e2e.Checker(URLS, request=recording, picture=b"jpeg", root=tmp_path).run()
    assert timeouts and all(t >= 300 for t in timeouts)


def test_a_recent_backup_passes_and_a_missing_one_is_only_skipped(tmp_path):
    names = by_name(run(tmp_path))
    assert names["a backup was made in the last 14 days"].status == "SKIP" and "backup.ps1" in names["a backup was made in the last 14 days"].detail
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "last_backup.json").write_text("{}")
    again = tmp_path / "again"
    again.mkdir()
    (again / "configs").mkdir()
    (again / "configs" / "backup_config.yaml").write_text(f"destination: \"{drive.as_posix()}\"\n")
    assert by_name(run(again))["a backup was made in the last 14 days"].status == "PASS"
