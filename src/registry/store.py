"""MLflow side of the registry: package the weights, create a model version, move aliases.

A registered model version holds a folder with the weight files and model_card.json: everything the API
(Phase 10) needs, including the operating confidence that was chosen on validation. Aliases (MLflow's way of
naming versions) are: production (served), challenger (passed the gates, not served), pending-approval
(would replace production, waits for --approve), reference (legacy models, not comparable).
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.registry.hashing import file_sha256  # noqa: F401 - also re-exported for older imports
from src.validation.common import git_info, utc_now




def client_for(uri: str) -> MlflowClient:
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def ensure_model(client: MlflowClient, name: str, description: str) -> None:
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name, description=description)


def current_production(client: MlflowClient, names: dict[str, str]) -> dict | None:
    """The version that holds the 'production' alias in any of the architecture models."""
    for arch, name in names.items():
        try:
            version = client.get_model_version_by_alias(name, "production")
        except MlflowException:
            continue
        tags = version.tags or {}
        return {"arch": arch, "name": name, "version": int(version.version), "f1": float(tags.get("val_f1", 0.0))}
    return None


def package(files: dict[str, Path], card: dict, folder: Path) -> Path:
    """Copy the weight files under fixed names next to the model card."""
    folder.mkdir(parents=True, exist_ok=True)
    card = dict(card)
    card["files"] = {}
    for target, source in files.items():
        shutil.copy2(source, folder / target)
        card["files"][target] = {"sha256": file_sha256(folder / target), "bytes": (folder / target).stat().st_size}
    (folder / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return folder


def register_version(client: MlflowClient, experiment_id: str, name: str, files: dict[str, Path], card: dict, tags: dict[str, str],
                     metrics: dict[str, float], extra_artifacts: list[Path] | None = None) -> int:
    """Log a packaging run (weights + card + metrics) and create a new version of the registered model from it."""
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(experiment_id=experiment_id, run_name=f"{name}_{utc_now()[:19]}") as run:
        folder = package(files, {**card, "registered_utc": utc_now(), **git_info()}, Path(tmp) / "model")
        mlflow.log_artifacts(str(folder), "model")
        for extra in extra_artifacts or []:
            if Path(extra).is_file():
                mlflow.log_artifact(str(extra), "evidence")
        mlflow.set_tags(tags)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        source = f"{run.info.artifact_uri}/model"
        run_id = run.info.run_id
    version = client.create_model_version(name, source=source, run_id=run_id, tags={k: str(v) for k, v in tags.items()})
    return int(version.version)


def move_alias(client: MlflowClient, name: str, alias: str, version: int) -> None:
    client.set_registered_model_alias(name, alias, str(version))


def clear_alias(client: MlflowClient, name: str, alias: str) -> None:
    try:
        client.delete_registered_model_alias(name, alias)
    except MlflowException:
        pass


def find_version(client: MlflowClient, name: str, weights_sha: str) -> int | None:
    """A version of this model that was made from exactly these weight files, so a second run does not create a duplicate."""
    for version in client.search_model_versions(f"name='{name}'"):
        if (version.tags or {}).get("weights_sha256") == weights_sha:
            return int(version.version)
    return None


def aliases_of(client: MlflowClient, name: str) -> dict[str, int]:
    try:
        return {a: int(v) for a, v in client.get_registered_model(name).aliases.items()}
    except MlflowException:
        return {}
