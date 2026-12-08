import os
import time

import pytest

from src.orchestration import deployments, worker


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "resolve", lambda text: tmp_path / text)
    monkeypatch.setattr(deployments, "resolve", lambda text: tmp_path / text)
    (tmp_path / "runs").mkdir()
    (tmp_path / "logs").mkdir()
    return tmp_path


def beat(home, age=0.0):
    (home / deployments.HEARTBEAT).write_text(str(time.time() - age), encoding="utf-8")


def test_status_follows_the_heartbeat_not_just_the_process_id(home, monkeypatch):
    monkeypatch.setattr(worker, "pid_alive", lambda pid: True)
    assert worker.status()["running"] is False
    beat(home)
    assert worker.status()["running"] is True
    beat(home, age=600)
    assert worker.status()["running"] is False


def test_start_does_nothing_when_the_worker_already_runs(home):
    beat(home)
    said = []
    launched = []
    assert worker.start(launcher=lambda: launched.append(1) or 1, server_up=lambda: True, say=said.append) == 0
    assert not launched and "already running" in said[0]


def test_start_waits_for_the_prefect_server_and_gives_up_politely(home):
    said = []
    code = worker.start(wait_server=0, server_up=lambda: False, launcher=lambda: pytest.fail("must not launch"), sleep=lambda s: None, say=said.append)
    assert code == 1 and "Prefect server does not answer" in said[0]


def test_start_launches_once_the_server_answers_and_reports_when_the_heartbeat_appears(home, monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(worker, "pid_alive", lambda pid: True)
    said = []

    def launcher():
        (home / worker.PID_FILE).write_text("4321")
        return 4321

    def sleep(_):
        if not beat_started:
            beat_started.append(1)
        elif len(beat_started) == 1:
            beat_started.append(2)
            beat(home)
    beat_started = []
    code = worker.start(server_up=lambda: next(answers), launcher=launcher, sleep=sleep, say=said.append)
    assert code == 0 and "process 4321" in said[0]


def test_a_worker_that_dies_at_start_is_reported_with_what_it_printed(home, monkeypatch):
    (home / worker.ERR_LOG).write_text("line one\nImportError: boom\n", encoding="utf-8")
    monkeypatch.setattr(worker, "pid_alive", lambda pid: False)
    said = []
    code = worker.start(server_up=lambda: True, launcher=lambda: 99, sleep=lambda s: None, say=said.append)
    assert code == 1 and any("ImportError: boom" in line for line in said)


def test_a_second_start_while_the_first_is_still_coming_up_does_not_launch_again(home, monkeypatch):
    (home / worker.PID_FILE).write_text("777")
    monkeypatch.setattr(worker, "pid_alive", lambda pid: True)
    launched = []
    states = {"n": 0}

    def sleep(_):
        states["n"] += 1
        if states["n"] == 2:
            beat(home)
    assert worker.start(launcher=lambda: launched.append(1) or 5, server_up=lambda: True, sleep=sleep, say=lambda s: None) == 0
    assert not launched


def test_stop_ends_the_process_and_removes_the_files(home, monkeypatch):
    (home / worker.PID_FILE).write_text("4321")
    beat(home)
    monkeypatch.setattr(worker, "pid_alive", lambda pid: True)
    killed = []
    assert worker.stop(killer=killed.append, say=lambda s: None) == 0
    assert killed == [4321]
    assert not (home / worker.PID_FILE).exists() and not (home / deployments.HEARTBEAT).exists()


def test_stop_leaves_a_hand_started_window_alone_and_says_so(home, monkeypatch):
    beat(home)
    said = []
    killed = []
    assert worker.stop(killer=killed.append, say=said.append) == 0
    assert not killed and "Close that window" in said[0] and (home / deployments.HEARTBEAT).exists()


def test_stop_when_nothing_runs_is_not_an_error(home):
    said = []
    assert worker.stop(say=said.append) == 0 and "not running" in said[0]


def test_the_launch_command_runs_the_deployments_module_hidden_and_logs_to_files(home, monkeypatch):
    seen = {}

    class FakeProcess:
        pid = 2468

    def fake_popen(command, **kwargs):
        seen.update(command=command, **kwargs)
        return FakeProcess()
    monkeypatch.setattr(worker.subprocess, "Popen", fake_popen)
    assert worker.launch() == 2468
    assert seen["command"][-2:] == ["-m", "src.orchestration.deployments"]
    assert seen["env"]["PYTHONUTF8"] == "1" and seen["env"]["PREFECT_API_URL"].endswith("/api")
    assert seen["stdin"] is worker.subprocess.DEVNULL
    assert ("creationflags" in seen) == (os.name == "nt") and ("start_new_session" in seen) == (os.name != "nt")
    assert (home / worker.PID_FILE).read_text() == "2468"
