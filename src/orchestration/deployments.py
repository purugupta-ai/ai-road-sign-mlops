"""Prefect deployments: run buttons in the dashboard and a weekly scheduled check, from one process.

    python -m src.orchestration.dashboards          starts MLflow, Prefect and this process
    python -m src.orchestration.deployments         this process alone (the Prefect server must be running)

Deployments (Prefect dashboard -> Deployments -> Run):
  full-pipeline   data -> train on Kaggle -> compare -> register           (no schedule: press Run)
  weekly-check    the same, but only when Roboflow has new data            (scheduled: Sunday 21:00 UTC)
  data            Roboflow -> checked, split and processed datasets
  compare         evaluate the run on validation (tick allow_test to score the test split, once per weights)
  tune-imgsz      retrain the detectors at another image size (default 960) on Kaggle and compare with the current models
  monitoring-check  drift check on the prediction log, retraining recommendation with approval (scheduled: daily)
  register        quality gates and registry (tick approve to let a better model replace production)

This process must stay running for runs to start; closing its window stops the schedule.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import yaml

from src.orchestration.dashboards import prefect_api_url, prefect_server_up
from src.validation.common import PROJECT_ROOT, resolve

HEARTBEAT = "runs/deployments_heartbeat.txt"


def load_config() -> dict:
    return yaml.safe_load(resolve("configs/deployments_config.yaml").read_text(encoding="utf-8"))


def build_deployments(schedule: bool = True) -> list:
    from prefect.flows import EntrypointType
    from prefect.schedules import Cron

    from src.orchestration.compare_flow import comparison_flow
    from src.orchestration.data_flow import data_flow
    from src.orchestration.monitoring_flow import monitoring_flow
    from src.orchestration.pipeline_flow import pipeline_flow
    from src.orchestration.registry_flow import registry_flow
    from src.orchestration.tune_flow import tune_flow
    cfg, mon = load_config()["weekly_check"], load_config()["monitoring_check"]
    module = EntrypointType.MODULE_PATH
    common = {"entrypoint_type": module}
    full = {"stages": ["data", "train", "compare", "register"], "profile": "full"}
    deployments = [
        pipeline_flow.to_deployment(name="full-pipeline", parameters=full, tags=["pipeline"],
                                    description="data, train on Kaggle, compare, register", **common),
        pipeline_flow.to_deployment(
            name="weekly-check", parameters={**full, "only_if_data_changed": True}, tags=["pipeline", "scheduled"],
            description="same as full-pipeline, but does nothing when Roboflow has no new data",
            schedule=Cron(cfg["cron"], timezone=cfg.get("timezone", "UTC")) if schedule and cfg.get("enabled", True) else None, **common),
        data_flow.to_deployment(name="data", tags=["data"], description="Roboflow to processed datasets", **common),
        comparison_flow.to_deployment(name="compare", tags=["evaluation"],
                                      description="validation comparison; allow_test scores the test split once per weights", **common),
        tune_flow.to_deployment(name="tune-imgsz", tags=["experiment"], parameters={"imgsz": 960},
                                description="retrain the two detectors at another image size on Kaggle (one seed) and compare on validation", **common),
        monitoring_flow.to_deployment(
            name="monitoring-check", tags=["monitoring", "scheduled"], parameters={"wait_for_approval": True},
            description="drift check on the prediction log; a retraining recommendation pauses the run until you approve or reject it",
            schedule=Cron(mon["cron"], timezone=mon.get("timezone", "UTC")) if schedule and mon.get("enabled", True) else None, **common),
        registry_flow.to_deployment(name="register", tags=["registry"],
                                    description="quality gates and registry; approve=true lets a better model replace production", **common),
    ]
    return deployments


def heartbeat_fresh(max_age_seconds: float = 90) -> bool:
    path = resolve(HEARTBEAT)
    try:
        return time.time() - float(path.read_text(encoding="utf-8")) < max_age_seconds
    except (OSError, ValueError):
        return False


def _beat(every: float) -> None:
    path = resolve(HEARTBEAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            path.write_text(str(time.time()), encoding="utf-8")
        except OSError:
            pass
        time.sleep(every)


def wait_for_server(seconds: int = 180) -> bool:
    for _ in range(seconds // 3):
        if prefect_server_up():
            return True
        time.sleep(3)
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Serve the Prefect deployments")
    p.add_argument("--no-schedule", action="store_true", help="run buttons only, no weekly check")
    args = p.parse_args(argv)
    os.chdir(PROJECT_ROOT)                                               # runs import src.*, so they must start in the project folder
    os.environ["PREFECT_API_URL"] = prefect_api_url()
    if not wait_for_server():
        print("ERROR: the Prefect server is not running. Start it with: python -m src.orchestration.dashboards")
        return 1
    threading.Thread(target=_beat, args=(float(load_config().get("heartbeat_seconds", 20)),), daemon=True).start()
    from prefect import serve
    deployments = build_deployments(schedule=not args.no_schedule)
    print("Serving deployments: " + ", ".join(d.name for d in deployments))
    print(f"Open {prefect_api_url().removesuffix('/api')} -> Deployments. Keep this window open.")
    serve(*deployments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
