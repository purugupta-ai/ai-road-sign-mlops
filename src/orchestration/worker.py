"""Runs the Prefect deployments program (the thing that does the work when you press Run) in the background.

    python -m src.orchestration.worker start      start it, hidden, once the Prefect server answers (does nothing if it already runs)
    python -m src.orchestration.worker stop       stop it
    python -m src.orchestration.worker status     running or not; exit code 0 when it runs

Why it exists: the Prefect in Docker shows the Run buttons, approvals and history, but the flows themselves run on the laptop
(they need the Kaggle key, the data and the MLflow store). This keeps that program alive without an open PowerShell window.
scripts/start_all.ps1 calls it, so one command starts everything.

Files: runs/deployments.pid (process id), runs/deployments_heartbeat.txt (written by the program every 20 s),
logs/deployments.out.log and logs/deployments.err.log (everything it prints).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from src.orchestration import deployments
from src.orchestration.dashboards import prefect_api_url, prefect_server_up
from src.validation.common import PROJECT_ROOT, resolve

PID_FILE = "runs/deployments.pid"
OUT_LOG = "logs/deployments.out.log"
ERR_LOG = "logs/deployments.err.log"


def read_pid() -> int | None:
    try:
        return int(resolve(PID_FILE).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def status() -> dict:
    """running = the program's heartbeat is fresh (it writes one every 20 s) or, for the first minute of its life, its process is alive."""
    pid = read_pid()
    beating = deployments.heartbeat_fresh()
    return {"running": beating, "pid": pid, "process_alive": pid_alive(pid), "heartbeat_fresh": beating}


def stop_tree(pid: int) -> None:
    """End the program and the flow runs it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
        return
    import signal
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        pass


def launch() -> int:
    """Start the program hidden, with its output in log files. Returns its process id."""
    for name in (OUT_LOG, ERR_LOG):
        resolve(name).parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PREFECT_API_URL": prefect_api_url(), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with open(resolve(OUT_LOG), "ab") as out, open(resolve(ERR_LOG), "ab") as err:
        process = subprocess.Popen([sys.executable, "-m", "src.orchestration.deployments"], cwd=PROJECT_ROOT, env=env,
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=err, **flags)
    resolve(PID_FILE).parent.mkdir(parents=True, exist_ok=True)
    resolve(PID_FILE).write_text(str(process.pid), encoding="utf-8")
    return process.pid


def tail(path: str, lines: int = 8) -> str:
    try:
        return "\n".join(resolve(path).read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def pid_file_age() -> float:
    try:
        return time.time() - resolve(PID_FILE).stat().st_mtime
    except OSError:
        return float("inf")


def start(wait_server: int = 300, wait_beat: int = 180, sleep=time.sleep, server_up=prefect_server_up, launcher=launch, say=print) -> int:
    state = status()
    if state["running"]:
        say("The pipeline worker is already running.")
        return 0
    pid = state["pid"]
    if not (state["process_alive"] and pid_file_age() < 600):              # not already on its way up
        deadline = time.time() + wait_server
        while not server_up():
            if time.time() > deadline:
                say("The Prefect server does not answer. Start the stack first (scripts\\start_all.ps1) and run this again.")
                return 1
            sleep(3)
        pid = launcher()
    deadline = time.time() + wait_beat
    while time.time() < deadline:
        if deployments.heartbeat_fresh():
            say(f"The pipeline worker is running (process {pid}). Run buttons are live; its log: {OUT_LOG}")
            return 0
        if not pid_alive(pid):
            break
        sleep(3)
    say("The pipeline worker did not come up. What it printed:")
    say(tail(ERR_LOG) or tail(OUT_LOG) or "(nothing)")
    return 1


def stop(killer=stop_tree, say=print) -> int:
    pid = read_pid()
    if pid and pid_alive(pid):
        killer(pid)
        say(f"Stopped the pipeline worker (process {pid}).")
    elif deployments.heartbeat_fresh():
        say("A pipeline worker is running that was not started by this tool (probably a PowerShell window you opened). Close that window to stop it.")
        return 0
    else:
        say("The pipeline worker was not running.")
    resolve(PID_FILE).unlink(missing_ok=True)
    resolve(deployments.HEARTBEAT).unlink(missing_ok=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Prefect deployments program in the background")
    parser.add_argument("action", choices=["start", "stop", "status"])
    args = parser.parse_args(argv)
    if args.action == "start":
        return start()
    if args.action == "stop":
        return stop()
    state = status()
    print(("running" if state["running"] else "not running") + f" (process {state['pid']}, heartbeat {'fresh' if state['heartbeat_fresh'] else 'missing or old'})")
    return 0 if state["running"] else 1


if __name__ == "__main__":
    sys.exit(main())
