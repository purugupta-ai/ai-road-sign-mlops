"""MLflow helpers: one place that knows where runs are stored and how results are logged.

Storage: a SQLite database plus an artifacts folder under ./mlflow (both ignored by Git; they hold
experiment history, not source code). Runs made on Kaggle are written to their own store there,
downloaded, and copied into this one by import_runs, with metric history and files, so the laptop
store holds every run.
"""
from __future__ import annotations

import re
from pathlib import Path

import mlflow
import yaml
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from src.validation.common import resolve

METRIC_NAME_BAD = re.compile(r"[^0-9A-Za-z_\-\. /]")


def load_settings(model_config_path: str = "configs/model_config.yaml") -> dict:
    return yaml.safe_load(resolve(model_config_path).read_text(encoding="utf-8"))["mlflow"]


def default_uri(settings: dict) -> str:
    db = resolve(settings["store_dir"]) / "mlflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + db.as_posix()


def clean_metric_name(name: str) -> str:
    return METRIC_NAME_BAD.sub("_", name.strip())


def configure(tracking_uri: str, experiment: str) -> str:
    """Point MLflow at a store and make sure the experiment exists. Returns the experiment id."""
    mlflow.set_tracking_uri(tracking_uri)
    found = mlflow.get_experiment_by_name(experiment)
    return found.experiment_id if found else mlflow.create_experiment(experiment)


def flatten(prefix: str, value, out: dict) -> dict:
    """Nested dict -> flat {name: number} (non-numbers are skipped)."""
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[clean_metric_name(prefix)] = float(value)
    return out


def log_baselines(model_config_path: str, scores: dict, positive: str, git: dict) -> None:
    settings = load_settings(model_config_path)
    experiment_id = configure(default_uri(settings), settings["experiments"]["baselines"])
    for name, by_split in scores.items():
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"baseline: {name}"):
            mlflow.set_tags({"kind": "baseline", "git_commit": str(git.get("git_commit")),
                             "git_dirty": str(git.get("git_dirty"))})
            mlflow.log_param("baseline", name)
            for split in ("val", "test"):
                r = by_split[split]
                pos = r["positive"]
                for key, value in {"accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"],
                                   "positive_recall": pos["recall"], "positive_precision": pos["precision"],
                                   "positive_f1": pos["f1"]}.items():
                    if value is not None:
                        mlflow.log_metric(f"{split}.{key}", float(value))


def import_runs(src_uri: str, dst_uri: str, tmp_dir: Path) -> dict:
    """Copy every finished run of the source store into the destination store.

    Parameters, tags, the full metric history and the artifacts are copied. A run that was imported
    before (tag imported_from_run_id) is skipped, so the import can be repeated safely.
    """
    src, dst = MlflowClient(src_uri), MlflowClient(dst_uri)
    imported = skipped = 0
    for experiment in src.search_experiments():
        if experiment.name == "Default":
            continue
        existing = dst.get_experiment_by_name(experiment.name)
        dst_id = existing.experiment_id if existing else dst.create_experiment(experiment.name)
        done = {r.data.tags.get("imported_from_run_id") for r in dst.search_runs([dst_id], max_results=50000)}
        for run in src.search_runs([experiment.experiment_id], max_results=50000):
            if run.info.status != "FINISHED":
                skipped += 1
                continue
            if run.info.run_id in done:
                skipped += 1
                continue
            new = dst.create_run(dst_id, start_time=run.info.start_time,
                                 tags={**{k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
                                       "imported_from_run_id": run.info.run_id, "imported_from_uri": src_uri,
                                       "mlflow.runName": run.data.tags.get("mlflow.runName", run.info.run_name or "")})
            metrics = [Metric(key, m.value, m.timestamp, m.step)
                       for key in run.data.metrics for m in src.get_metric_history(run.info.run_id, key)]
            for start in range(0, max(len(metrics), 1), 900):
                dst.log_batch(new.info.run_id, metrics=metrics[start:start + 900])
            params = [Param(k, str(v)[:6000]) for k, v in run.data.params.items()]
            for start in range(0, max(len(params), 1), 90):
                dst.log_batch(new.info.run_id, params=params[start:start + 90])
            local = src.download_artifacts(run.info.run_id, "", str(tmp_dir / run.info.run_id))
            if Path(local).exists() and any(Path(local).iterdir()):
                dst.log_artifacts(new.info.run_id, local)
            dst.set_terminated(new.info.run_id, "FINISHED", end_time=run.info.end_time)
            imported += 1
    return {"imported": imported, "skipped": skipped}
