"""The whole MLOps pipeline in one flow: data -> training -> comparison.

    python -m src.orchestration.pipeline_run --stages data,train,compare --profile full

Each stage is its own flow, so every one has its own page in the Prefect dashboard and can also be run alone.
--only-if-data-changed makes a scheduled run cheap: nothing is retrained when Roboflow has no new data.
"""
from __future__ import annotations

from prefect import flow

from src.orchestration import pipeline as pl
from src.orchestration.compare_flow import comparison_flow
from src.orchestration.data_flow import data_flow
from src.orchestration.flow import training_flow
from src.orchestration.registry_flow import registry_flow

ALL_STAGES = ("data", "train", "compare", "register")


@flow(name="road-sign-mlops-pipeline", log_prints=True)
def pipeline_flow(stages: list[str] | None = None, profile: str = "full", skip_ingest: bool = False, force_data: bool = False,
                  only_if_data_changed: bool = False, outputs_dir: str = "", allow_test: bool = False,
                  legacy_args: list[str] | None = None, only_ids: str = "", approve: bool = False, tag: str = "") -> dict:
    stages = list(stages or ALL_STAGES)
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; choose from {list(ALL_STAGES)}")
    result: dict = {"stages": stages}
    if "data" in stages:
        result["data"] = data_flow(skip_ingest=skip_ingest, force=force_data)
        if only_if_data_changed and not result["data"]["changed"]:
            print("No new data since the last run: training and comparison are skipped.")
            return result
    train_tag = tag or pl.new_tag(profile)
    if "train" in stages:
        result["training_report"] = training_flow(profile=profile, outputs_dir=outputs_dir, tag=train_tag)
        result["tag"] = train_tag
    if "compare" in stages:
        result["comparison_report"] = comparison_flow(tag=result.get("tag", tag), allow_test=allow_test, legacy_args=legacy_args, only_ids=only_ids)
    if "register" in stages:
        result["registry_report"] = registry_flow(tag=result.get("tag", tag), approve=approve, legacy_args=legacy_args)
    return result
