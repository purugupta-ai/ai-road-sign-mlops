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
from src.registry import deploy, gates, register, store
from src.tracking.mlflow_utils import default_uri, load_settings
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
    watch = served_versions()
    register_task(["--tag", tag] + (["--approve"] if approve else []) + list(legacy_args or []))
    report = resolve("artifacts/reports") / f"registry_{tag}.md"
    print(f"Registry report: {report}")
    reports.publish(report, "registry", "quality gates and registry result")
    deploy_after_promotion(watch)
    return str(report)


def served_versions():
    """(client, names, aliases now) or None when it cannot be read; reading must never stop a registration."""
    try:
        rcfg = gates.load_registry_config()
        names = {a: rcfg["models"][a] for a in ("arch1", "arch2")}
        client = store.client_for(default_uri(load_settings()))
        return client, names, deploy.snapshot(client, names), deploy.load_config()
    except Exception as error:                                           # noqa: BLE001
        print(f"(could not read the registry before registering: {error.__class__.__name__}; automatic deployment is skipped)")
        return None


def deploy_after_promotion(watch) -> dict | None:
    """When the registration changed which version serves, export, refresh and reload. Never fails the flow."""
    if watch is None or not watch[3].get("enabled", True):
        return None
    client, names, before, cfg = watch
    try:
        after = deploy.snapshot(client, names)
        if not deploy.changed(before, after):
            print("Registry: the served versions did not change, so nothing is deployed.")
            return None
        print(f"Registry: the served versions changed {before} -> {after}; deploying.")
        result = deploy.deploy(cfg, deploy.wanted_versions(after, names))
        out = resolve("artifacts/reports") / f"deploy_{result['generated_utc'][:19].replace(':', '').replace('-', '')}.md"
        out.write_text(deploy.markdown(result, f"registry changed {before} -> {after}"), encoding="utf-8")
        reports.publish(out, "deploy", "deployment after promotion")
        if not result["ok"]:
            print("WARNING - deployment after promotion: a step failed. The previous model keeps serving. See " + str(out))
        return result
    except Exception as error:                                           # noqa: BLE001 - the promotion itself already succeeded
        print(f"(automatic deployment stopped: {error.__class__.__name__}: {error})")
        return None
