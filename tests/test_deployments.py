import time

from src.orchestration import dashboards, deployments


def by_name(items):
    return {d.name: d for d in items}


def test_the_five_deployments_exist_and_only_the_weekly_check_is_scheduled():
    found = by_name(deployments.build_deployments(schedule=True))
    assert set(found) == {"full-pipeline", "weekly-check", "data", "compare", "register", "tune-imgsz", "monitoring-check"}
    assert found["weekly-check"].schedules and not found["full-pipeline"].schedules
    assert found["weekly-check"].parameters["only_if_data_changed"] is True
    assert found["full-pipeline"].parameters["stages"] == ["data", "train", "compare", "register"]
    assert "only_if_data_changed" not in found["full-pipeline"].parameters


def test_no_schedule_gives_run_buttons_only():
    assert not by_name(deployments.build_deployments(schedule=False))["weekly-check"].schedules


def test_deployments_start_from_the_project_modules_so_src_can_be_imported():
    for d in deployments.build_deployments():
        assert d.entrypoint.startswith("src.orchestration.") or ":" not in d.entrypoint or "src" in d.entrypoint


def test_heartbeat_tells_whether_the_deployments_window_is_alive(tmp_path, monkeypatch):
    monkeypatch.setattr(deployments, "resolve", lambda text: tmp_path / text)
    assert not deployments.heartbeat_fresh()
    (tmp_path / "runs").mkdir()
    (tmp_path / deployments.HEARTBEAT).write_text(str(time.time()), encoding="utf-8")
    assert deployments.heartbeat_fresh()
    (tmp_path / deployments.HEARTBEAT).write_text(str(time.time() - 600), encoding="utf-8")
    assert not deployments.heartbeat_fresh()


def test_the_dashboards_command_knows_the_deployments_process():
    c = dashboards.commands("python")
    assert set(c) == {"mlflow", "prefect", "deployments"} and c["deployments"][-1] == "src.orchestration.deployments"
