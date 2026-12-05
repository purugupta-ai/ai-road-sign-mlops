"""Print one line per training run: epochs run, best epoch, best score, time. Read-only.

    python -m src.tracking.runs_table

Use it to judge whether early stopping cut a run short (best epoch near the last epoch) or the model
overfitted (best epoch long before the last one), before deciding to tune anything.
"""
from __future__ import annotations

import argparse
import sys

from mlflow.tracking import MlflowClient

from src.tracking.mlflow_utils import default_uri, load_settings

EXPERIMENTS = ("arch1_yolo26s_2class", "arch2_yolo26s_1class", "arch2_convnext_tiny")


def detector_key(client, run_id: str) -> str | None:
    keys = list(client.get_run(run_id).data.metrics)
    return next((k for k in keys if "mAP50-95" in k), None)


def summarise_run(client: MlflowClient, run) -> dict:
    data = run.data
    row = {"run": data.tags.get("mlflow.runName", run.info.run_id[:8]), "status": run.info.status,
           "minutes": round(data.metrics.get("resource.train_seconds", 0) / 60, 1)}
    key = detector_key(client, run.info.run_id)
    if key:                                                           # detector: per-epoch history of the fitness metric
        history = client.get_metric_history(run.info.run_id, key)
        values = {m.step: m.value for m in history}
        if values:
            best = max(values, key=values.get)
            row.update(epochs=max(values), best_epoch=best,                # Ultralytics counts epochs from 1
                        best_score=round(values[best], 4), last_score=round(values[max(values)], 4))
    elif "best.epoch" in data.metrics:                                # classifier
        history = client.get_metric_history(run.info.run_id, "val.balanced_accuracy")
        row.update(epochs=len(history), best_epoch=int(data.metrics["best.epoch"]) + 1,
                   best_score=round(data.metrics.get("best.val.balanced_accuracy", float("nan")), 4),
                   last_score=round(history[-1].value, 4) if history else None)
    return row


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    client = MlflowClient(default_uri(load_settings()))
    print(f"{'experiment':24s} {'run':36s} {'epochs':>6s} {'best':>5s} {'best score':>10s} {'last score':>10s} {'min':>6s}")
    for name in EXPERIMENTS:
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            continue
        for run in sorted(client.search_runs([experiment.experiment_id]), key=lambda r: r.data.tags.get("mlflow.runName", "")):
            row = summarise_run(client, run)
            print(f"{name:24s} {row['run']:36s} {row.get('epochs', '-'):>6} {row.get('best_epoch', '-'):>5} "
                  f"{row.get('best_score', '-'):>10} {row.get('last_score', '-'):>10} {row['minutes']:>6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
