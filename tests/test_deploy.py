import urllib.error

import pytest

from src.orchestration import registry_flow
from src.registry import deploy, store

NAMES = {"arch1": "m-arch1", "arch2": "m-arch2"}
CFG = {"reload_url": "http://api.test", "timeout_seconds": 5}


def ok_run(args, timeout):
    return True, "bundle written"


def api(served, reload_status=200, up=True):
    calls = []

    def call(url, method="GET", key=None, timeout=0):
        calls.append((method, url.rsplit("/", 1)[-1], key))
        if not up:
            raise urllib.error.URLError("refused")
        if url.endswith("/reload") and reload_status != 200:
            raise urllib.error.HTTPError(url, reload_status, "Unauthorized", {}, None)
        if url.endswith("/models"):
            return 200, {alias: {"version": v} for alias, v in served.items()}
        return 200, {}
    call.calls = calls
    return call


def steps_of(result):
    return {s["step"]: s["status"] for s in result["steps"]}


WANTED = {"production": {"name": "m-arch1", "version": 2}, "challenger": {"name": "m-arch2", "version": 1}}


def test_a_full_deployment_runs_every_step_in_order_and_verifies_the_served_versions():
    order = []
    result = deploy.deploy(CFG, WANTED, run=lambda a, t: order.append(a[1]) or (True, ""), backup=lambda: order.append("db") or ("ok", "copy"),
                           refresh=lambda: order.append("docker") or ("ok", "3 paths"), call=api({"production": 2, "challenger": 1}), say=lambda s: None)
    assert result["ok"] and order == ["db", "--export-bundle", "docker"]
    assert [s["step"] for s in result["steps"]][-1].startswith("reload the API")


def test_a_wrong_version_after_reload_is_a_failure_that_names_it():
    result = deploy.deploy(CFG, WANTED, run=ok_run, backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=api({"production": 1, "challenger": 1}), say=lambda s: None)
    assert not result["ok"] and "production: serves v1 instead of v2" in result["steps"][-1]["detail"]


def test_an_api_that_is_not_running_is_skipped_not_failed():
    result = deploy.deploy(CFG, WANTED, run=ok_run, backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=api({}, up=False), say=lambda s: None)
    assert result["ok"] and result["steps"][-1]["status"] == "skipped" and "reads the new bundle when it starts" in result["steps"][-1]["detail"]


def test_a_missing_api_key_is_explained(monkeypatch):
    monkeypatch.delenv("ROAD_SIGN_API_KEY", raising=False)
    result = deploy.deploy(CFG, WANTED, run=ok_run, backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=api({}, reload_status=401), say=lambda s: None)
    assert not result["ok"] and "ROAD_SIGN_API_KEY" in result["steps"][-1]["detail"]


def test_the_api_key_is_sent_when_it_is_set(monkeypatch):
    monkeypatch.setenv("ROAD_SIGN_API_KEY", "secret")
    call = api({"production": 2, "challenger": 1})
    deploy.deploy(CFG, WANTED, run=ok_run, backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=call, say=lambda s: None)
    assert ("POST", "reload", "secret") in call.calls


def test_a_failing_step_does_not_stop_the_next_ones_and_never_raises():
    def boom():
        raise OSError("disk full")
    result = deploy.deploy(CFG, WANTED, run=lambda a, t: (False, "ImportError: x"), backup=boom, refresh=lambda: ("ok", ""), call=api({"production": 2, "challenger": 1}), say=lambda s: None)
    status = steps_of(result)
    assert not result["ok"] and status["backup of the MLflow database"] == "failed" and status["export the model bundle"] == "failed"
    assert status["refresh the MLflow copy for Docker"] == "ok" and list(status.values())[-1] == "ok"
    assert "OSError: disk full" in result["steps"][0]["detail"]


def test_switched_off_steps_are_skipped_and_an_empty_config_uses_the_defaults():
    result = deploy.deploy({"backup": False, "bundle": False, "docker_copy": False}, WANTED, call=api({}, up=False), say=lambda s: None)
    assert [s["status"] for s in result["steps"]] == ["skipped"] * 3 + ["skipped"]
    assert deploy.deploy({}, WANTED, run=ok_run, backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=api({"production": 2, "challenger": 1}), say=lambda s: None)["ok"]


def test_the_report_says_plainly_what_happened():
    failed = deploy.deploy(CFG, WANTED, run=lambda a, t: (False, "boom"), backup=lambda: ("ok", ""), refresh=lambda: ("ok", ""), call=api({}, up=False), say=lambda s: None)
    text = deploy.markdown(failed, "test")
    assert "A step failed" in text and "previous model keeps serving" in text and "| export the model bundle | failed | boom |" in text
    assert "The new model is serving" in deploy.markdown({**failed, "ok": True}, "test")


# ----------------------------------------------------------------------------- what counts as a change, and the flow hook
@pytest.fixture
def client(tmp_path):
    c = store.client_for(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    for name in NAMES.values():
        store.ensure_model(c, name, "test")
        for _ in range(2):
            c.create_model_version(name, source=str(tmp_path), tags={"val_f1": "0.7"})
    return c


def test_snapshot_lists_only_the_served_aliases_and_detects_a_move(client):
    store.move_alias(client, "m-arch1", "production", 1)
    store.move_alias(client, "m-arch2", "challenger", 1)
    client.set_registered_model_alias("m-arch1", "other", "2")
    before = deploy.snapshot(client, NAMES)
    assert before == {"arch1": {"production": 1}, "arch2": {"challenger": 1}}
    store.move_alias(client, "m-arch1", "production", 2)
    after = deploy.snapshot(client, NAMES)
    assert deploy.changed(before, after) and not deploy.changed(after, deploy.snapshot(client, NAMES))
    assert deploy.wanted_versions(after, NAMES) == {"production": {"name": "m-arch1", "version": 2}, "challenger": {"name": "m-arch2", "version": 1}}


def test_the_flow_deploys_only_when_the_served_versions_changed(client, tmp_path, monkeypatch):
    monkeypatch.setattr(registry_flow, "resolve", lambda text: tmp_path / text)
    (tmp_path / "artifacts" / "reports").mkdir(parents=True)
    monkeypatch.setattr(registry_flow.reports, "publish", lambda *a, **k: True)
    seen = []
    monkeypatch.setattr(registry_flow.deploy, "deploy", lambda cfg, wanted: seen.append(wanted) or {"ok": True, "generated_utc": "2026-12-08T10:00:00+00:00", "steps": [], "wanted": wanted})
    watch = (client, NAMES, deploy.snapshot(client, NAMES), {"enabled": True})
    assert registry_flow.deploy_after_promotion(watch) is None and not seen                 # nothing moved
    store.move_alias(client, "m-arch1", "production", 1)
    assert registry_flow.deploy_after_promotion(watch)["ok"] and seen == [{"production": {"name": "m-arch1", "version": 1}}]
    assert list((tmp_path / "artifacts" / "reports").glob("deploy_*.md"))


def test_the_flow_hook_is_off_when_disabled_or_unreadable_and_never_raises(client, monkeypatch):
    monkeypatch.setattr(registry_flow.deploy, "deploy", lambda *a, **k: pytest.fail("must not deploy"))
    store.move_alias(client, "m-arch1", "production", 1)
    assert registry_flow.deploy_after_promotion(None) is None
    assert registry_flow.deploy_after_promotion((client, NAMES, {}, {"enabled": False})) is None
    monkeypatch.setattr(registry_flow.deploy, "snapshot", lambda *a: (_ for _ in ()).throw(RuntimeError("registry gone")))
    assert registry_flow.deploy_after_promotion((client, NAMES, {}, {"enabled": True})) is None


def test_the_settings_file_is_merged_over_the_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "resolve", lambda text: tmp_path / text)
    assert deploy.load_config() == deploy.DEFAULTS                      # no file: defaults
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "deploy_config.yaml").write_text("enabled: false\nreload_url: http://x:1\n")
    cfg = deploy.load_config()
    assert cfg["enabled"] is False and cfg["reload_url"] == "http://x:1" and cfg["bundle"] is True


def test_the_shipped_settings_file_is_valid_and_complete():
    import yaml
    shipped = yaml.safe_load(open("configs/deploy_config.yaml", encoding="utf-8"))
    assert set(shipped) == set(deploy.DEFAULTS)
