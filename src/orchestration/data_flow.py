"""The data half of the pipeline as a Prefect flow: Roboflow -> checked, split, processed datasets.

    python -m src.orchestration.pipeline_run --stages data

Stages (each one an existing, tested command with a pass/fail exit code; a failure stops the flow):
  ingest    download new images and annotations from Roboflow (files already on disk are kept, never changed)
  validate  integrity, annotation, duplicate, curation, label and bias checks
  split     grouped split; images that already have a split keep it, so the old test results stay valid
  process   upright images, black bars cut, detector files and crops
  signs     one-class copy of the detector dataset for Architecture 2
  baselines shortcut baselines (they must be beaten by the models)

A fingerprint of the raw manifest and the curation decisions is stored after every successful run. When it has
not changed and the outputs exist, the flow reports "up to date" and skips the heavy stages. The dataset version
(fingerprints, split counts, commit) is written to artifacts/reports/dataset_version.json and logged to MLflow.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

from prefect import flow, get_run_logger, task

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

STAGES = [
    ("ingest", "src.ingestion.roboflow_ingest"),
    ("validate", "src.validation.run_all"),
    ("split", "src.data_splitting.make_split"),
    ("process", "src.processing.build_dataset"),
    ("signs", "src.models.signs_dataset"),
    ("baselines", "src.evaluation.baselines"),
]
STATE_FILE = "runs/data_pipeline/state.json"
CURATION_INPUTS = ("configs/label_corrections.csv", "configs/image_exclusions.csv", "configs/data_config.yaml")
KEY_OUTPUTS = ("data/splits/split_assignments.csv", "data/processed/yolo/data.yaml", "data/processed_signs/data.yaml")


def file_sha256(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(config_path: str = "configs/data_config.yaml") -> str:
    """Identifies the data and the decisions made about it: if it is the same, the processed datasets are the same."""
    cfg = load_config(config_path)
    parts = [file_sha256(resolve(cfg["paths"]["raw_dir"]) / "manifest.csv")]
    parts += [file_sha256(resolve(p)) for p in CURATION_INPUTS]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def read_state() -> dict:
    path = resolve(STATE_FILE)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def outputs_exist() -> bool:
    return all(resolve(p).is_file() for p in KEY_OUTPUTS)


def run_stage(name: str, module_name: str, config_path: str) -> None:
    module = importlib.import_module(module_name)
    argv = ["--config", config_path]
    code = int(module.run(module.parse_args(argv)) or 0)
    if code != 0:
        raise RuntimeError(f"stage '{name}' failed (exit code {code}); read its report in artifacts/reports and fix the data or the settings")


@task(name="ingest from Roboflow", retries=2, retry_delay_seconds=60)
def ingest_task(config_path: str) -> None:
    run_stage("ingest", "src.ingestion.roboflow_ingest", config_path)


@task(name="data stage")
def stage_task(name: str, module_name: str, config_path: str) -> None:
    run_stage(name, module_name, config_path)


@task(name="record dataset version")
def version_task(config_path: str, before: str, after: str) -> dict:
    cfg = load_config(config_path)
    split_summary = resolve("data/splits/split_summary.json")
    split = json.loads(split_summary.read_text(encoding="utf-8")) if split_summary.is_file() else {}
    record = {"generated_utc": utc_now(), **git_info(), "fingerprint": after, "previous_fingerprint": before or None,
              "changed": after != before, "split_fingerprint": split.get("split_fingerprint"),
              "dataset_fingerprint": split.get("dataset_fingerprint"), "split_counts": split.get("metrics"),
              "classes": cfg["class_names"]}
    write_text_atomic(resolve("artifacts/reports/dataset_version.json"), json.dumps(record, indent=2))
    write_text_atomic(resolve(STATE_FILE), json.dumps({"fingerprint": after, "updated_utc": record["generated_utc"]}, indent=2))
    try:                                                                  # tracking must never break the data run
        import mlflow
        from src.tracking.mlflow_utils import configure, default_uri, load_settings
        settings = load_settings()
        experiment = settings.get("experiments", {}).get("data", "data_pipeline")
        experiment_id = configure(default_uri(settings), experiment)
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"data_{after}"):
            mlflow.set_tags({"fingerprint": after, "changed": str(record["changed"]), "git_commit": str(record.get("git_commit"))})
            mlflow.log_artifact(str(resolve("artifacts/reports/dataset_version.json")))
    except Exception as error:                                            # noqa: BLE001
        get_run_logger().warning(f"MLflow logging of the dataset version skipped: {error}")
    return record


@flow(name="road-sign-data", log_prints=True)
def data_flow(config_path: str = "configs/data_config.yaml", skip_ingest: bool = False, force: bool = False) -> dict:
    """Returns {"changed": bool, "fingerprint": str, "skipped": bool}."""
    before = read_state().get("fingerprint", "")
    if not skip_ingest:
        ingest_task(config_path)
    after = fingerprint(config_path)
    if after == before and outputs_exist() and not force:
        print(f"Data is up to date (fingerprint {after}); processed datasets are reused.")
        return {"changed": False, "fingerprint": after, "skipped": True}
    for name, module_name in STAGES[1:]:
        stage_task(name, module_name, config_path)
    version_task(config_path, before, after)
    print(f"Data pipeline finished: fingerprint {after} ({'new data' if after != before else 'rebuilt'}).")
    return {"changed": after != before, "fingerprint": after, "skipped": False}
