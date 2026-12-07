"""The Prefect flow: one command from processed data to evaluated models.

    python -m src.orchestration.run --profile smoke      # minutes: proves the whole chain on a few epochs
    python -m src.orchestration.run --profile full       # three seeds of both architectures

Stages: preflight -> package and upload (only what changed) -> train on a Kaggle GPU -> download ->
import into MLflow -> evaluate on validation -> summary. Every stage is a Prefect task, so the Prefect
dashboard shows it, and network stages retry.
"""
from __future__ import annotations

import json
from pathlib import Path

from prefect import flow, get_run_logger, task

from src.orchestration import kaggle_runner as kr
from src.orchestration import pipeline as pl
from src.tracking.mlflow_utils import default_uri, load_settings
from src.orchestration import reports
from src.validation.common import resolve, write_text_atomic


@task(name="preflight")
def preflight_task(need_kaggle: bool) -> None:
    problems = pl.preflight(need_kaggle)
    if problems:
        raise RuntimeError("Cannot start: " + "; ".join(problems))


def retry_only_unexpected_errors(task, task_run, state) -> bool:
    """A KaggleError is a clear, deliberate failure (bad package, failed job, time limit): retrying only wastes time or GPU hours."""
    return not isinstance(state.result(raise_on_failure=False), kr.KaggleError)


@task(name="train on Kaggle", retries=1, retry_delay_seconds=120, retry_condition_fn=retry_only_unexpected_errors)
def train_task(mcfg: dict, jobs: list[dict], work: str, outputs: str, resume: bool = False) -> dict:
    api = kr.get_api()
    if resume:
        return pl.download_finished_kernel(api, __import__("os").environ["KAGGLE_USERNAME"], mcfg, Path(outputs),
                                           log=get_run_logger().info)
    return pl.upload_and_train(api, __import__("os").environ["KAGGLE_USERNAME"], mcfg, jobs, Path(work), Path(outputs),
                               log=get_run_logger().info)


@task(name="import runs into MLflow")
def import_task(outputs: str, jobs: list[dict], work: str) -> dict:
    uri = default_uri(load_settings())
    return pl.import_outputs(Path(outputs), jobs, uri, Path(work) / "import_tmp")


@task(name="evaluate on validation")
def evaluate_task(arch: int, seed: int, outputs: str, tag: str) -> None:
    from src.evaluation import evaluate
    args = pl.evaluation_args(arch, seed, Path(outputs), tag)
    if evaluate.run(evaluate.parse_args(args)) != 0:
        raise RuntimeError(f"evaluation of architecture {arch}, seed {seed} failed")


@task(name="summary")
def summary_task(tag: str, seeds: list[int], positive: str) -> str:
    reports = resolve("artifacts/reports")
    summary = pl.summarise(tag, seeds, reports / "evaluation", reports / "baselines_report.json")
    write_text_atomic(reports / f"training_summary_{tag}.json", json.dumps(summary, indent=2))
    text = pl.summary_markdown(summary, positive)
    write_text_atomic(reports / f"training_summary_{tag}.md", text)
    return str(reports / f"training_summary_{tag}.md")


@flow(name="road-sign-training", log_prints=True)
def training_flow(profile: str = "smoke", outputs_dir: str = "", tag: str = "", resume: bool = False) -> str:
    """profile: smoke or full. outputs_dir: use finished outputs (Colab or a manual download) instead of Kaggle."""
    mcfg = pl.load_model_config()
    orch = mcfg["orchestration"]
    spec = orch["profiles"][profile]
    seeds = list(spec["seeds"])
    tag = tag or pl.new_tag(profile)
    work = resolve(orch["work_dir"])
    outputs = work / tag / "outputs"
    jobs = kr.build_jobs(spec, mcfg)
    import yaml
    positive = yaml.safe_load(resolve("configs/data_config.yaml").read_text(encoding="utf-8"))["positive_class"]

    preflight_task(need_kaggle=not outputs_dir)
    if outputs_dir:
        pl.copy_manual_outputs(Path(outputs_dir), outputs)
    else:
        print(train_task(mcfg, jobs, str(work), str(outputs), resume))
    print(import_task(str(outputs), jobs, str(work / tag)))
    for seed in seeds:
        for arch in (1, 2):
            evaluate_task(arch, seed, str(outputs), tag)
    report = summary_task(tag, seeds, positive)
    print(f"Summary: {report}")
    reports.publish(report, f"training-{tag}", "training summary")
    return report
