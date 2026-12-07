"""Start the MLflow and Prefect dashboards.

    python -m src.orchestration.dashboards            start MLflow, Prefect and the deployments, each in its own window
    python -m src.orchestration.dashboards --status   say what is running
    python -m src.orchestration.dashboards --no-deployments    only the two dashboards

MLflow  http://127.0.0.1:5000   every training, evaluation and baseline run, metrics per epoch, weights
Prefect http://127.0.0.1:4200   each pipeline run, its stages, logs, retries and failures; Deployments has the Run buttons
The deployments window (src.orchestration.deployments) runs the buttons and the weekly check: keep it open.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request

import yaml

from src.tracking.mlflow_utils import default_uri, load_settings
from src.validation.common import resolve


def ports() -> dict:
    cfg = yaml.safe_load(resolve("configs/model_config.yaml").read_text(encoding="utf-8"))
    return cfg["orchestration"]["dashboards"]


def prefect_api_url() -> str:
    return f"http://127.0.0.1:{ports()['prefect_port']}/api"


def is_up(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status < 500
    except Exception:
        return False


def prefect_server_up() -> bool:
    return is_up(prefect_api_url() + "/health")


def mlflow_up() -> bool:
    return is_up(f"http://127.0.0.1:{ports()['mlflow_port']}/health")


def commands(python: str = sys.executable) -> dict[str, list[str]]:
    p = ports()
    return {
        "mlflow": [python, "-m", "mlflow", "ui", "--backend-store-uri", default_uri(load_settings()),
                   "--host", "127.0.0.1", "--port", str(p["mlflow_port"])],
        "prefect": [python, "-m", "prefect", "server", "start", "--host", "127.0.0.1", "--port", str(p["prefect_port"])],
        "deployments": [python, "-m", "src.orchestration.deployments"],
    }


def start(name: str, command: list[str]) -> None:
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0          # own window on Windows: close it to stop the dashboard
    env = {**os.environ, "PREFECT_API_URL": prefect_api_url()} if name in ("prefect", "deployments") else None
    subprocess.Popen(command, creationflags=flags, env=env, cwd=str(resolve(".")))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Start the MLflow and Prefect dashboards")
    p.add_argument("--status", action="store_true")
    p.add_argument("--no-deployments", action="store_true", help="do not start the run buttons and the weekly check")
    args = p.parse_args(argv)
    ports_ = ports()
    urls = {"mlflow": f"http://127.0.0.1:{ports_['mlflow_port']}", "prefect": f"http://127.0.0.1:{ports_['prefect_port']}"}
    from src.orchestration.deployments import heartbeat_fresh
    running = {"mlflow": mlflow_up(), "prefect": prefect_server_up()}
    if not args.status:
        for name in ("mlflow", "prefect"):
            if not running[name]:
                start(name, commands()[name])
        for _ in range(40):                                                    # servers need up to a minute to start
            running = {"mlflow": mlflow_up(), "prefect": prefect_server_up()}
            if all(running.values()):
                break
            time.sleep(2)
        if not args.no_deployments and running["prefect"] and not heartbeat_fresh():
            start("deployments", commands()["deployments"])
            for _ in range(15):
                if heartbeat_fresh():
                    break
                time.sleep(2)
    for name in urls:
        print(f"{name:8s} {urls[name]}  {'running' if running[name] else 'NOT running (still starting? run with --status in a minute)'}")
    print(f"deployments  {'serving (run buttons and weekly check active)' if heartbeat_fresh() else 'NOT serving'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
