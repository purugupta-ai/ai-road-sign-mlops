"""Give the monitoring result to Prometheus, so Grafana can chart it and Alertmanager can alert on it.

A monitoring check is a short batch job, not a server, so it pushes its numbers to the Pushgateway, which Prometheus scrapes.
"""
from __future__ import annotations

import time

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

STATUS_VALUE = {"ok": 0, "insufficient_data": 0, "warn": 1, "alert": 2}


def build_registry(drift: dict, decision: dict, pending: int) -> CollectorRegistry:
    registry = CollectorRegistry()
    Gauge("roadsign_drift_status", "0 ok, 1 warning, 2 drift", registry=registry).set(STATUS_VALUE[drift["status"]])
    Gauge("roadsign_drift_share", "Share of monitored features that drifted", registry=registry).set(drift["share_drifted"])
    Gauge("roadsign_drift_pictures", "Pictures in the monitoring window", registry=registry).set(drift["n_current"])
    Gauge("roadsign_retrain_recommended", "1 when this check recommends retraining", registry=registry).set(1 if decision["recommend_retrain"] else 0)
    Gauge("roadsign_retrain_pending_approval", "Retraining recommendations waiting for a person", registry=registry).set(pending)
    Gauge("roadsign_monitor_last_run_timestamp", "Unix time of the last monitoring check", registry=registry).set(time.time())
    psi = Gauge("roadsign_feature_psi", "Population stability index per feature", ["feature"], registry=registry)
    for name, f in drift["features"].items():
        if "psi" in f:
            psi.labels(name).set(f["psi"])
    return registry


def push(drift: dict, decision: dict, pending: int, cfg: dict, pusher=push_to_gateway) -> bool:
    """Best effort: monitoring still works when the Pushgateway is not running."""
    if not cfg.get("enabled", False):
        return False
    try:
        pusher(cfg["url"].removeprefix("http://"), job="road_sign_monitoring", registry=build_registry(drift, decision, pending))
        return True
    except Exception as error:                                           # noqa: BLE001
        print(f"(metrics not pushed to {cfg['url']}: {error.__class__.__name__}; start it with: docker compose --profile monitoring up -d)")
        return False
