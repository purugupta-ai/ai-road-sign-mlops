"""Phase 9 as a Prefect flow: quality gates, then registration in the MLflow Model Registry.

    python -m src.orchestration.pipeline_run --stages register
    python -m src.orchestration.pipeline_run --stages register --approve        # let a better model replace production

It reads the comparison report of the run (the compare stage must have run), so it is also the last stage of
    python -m src.orchestration.pipeline_run --stages data,train,compare,register
The result is visible in the MLflow web page under "Models" and in artifacts/reports/registry_<tag>.md.
"""
from __future__ import annotations

from prefect import flow, get_run_logger, task

from src.orchestration import reports
from src.orchestration import pipeline as pl
from src.orchestration.compare_flow import newest_full_tag
from src.registry import register
from src.validation.common import resolve


@task(name="check comparison report")
def check_task(tag: str) -> None:
    register.report_path(tag)                                              # raises with a clear message when missing


@task(name="gates and registration")
def register_task(argv: list[str]) -> None:
    if register.run(register.parse_args(argv)) != 0:
        raise RuntimeError("registration failed")


@flow(name="road-sign-registry", log_prints=True)
def registry_flow(tag: str = "", approve: bool = False, legacy_args: list[str] | None = None) -> str:
    mcfg = pl.load_model_config()
    tag = tag or newest_full_tag(resolve(mcfg["orchestration"]["work_dir"])) or ""
    if not tag:
        raise RuntimeError("no full training run found; run: python -m src.orchestration.pipeline_run --stages data,train,compare")
    get_run_logger().info(f"registering run {tag}")
    check_task(tag)
    register_task(["--tag", tag] + (["--approve"] if approve else []) + list(legacy_args or []))
    report = resolve("artifacts/reports") / f"registry_{tag}.md"
    print(f"Registry report: {report}")
    reports.publish(report, "registry", "quality gates and registry result")
    return str(report)
