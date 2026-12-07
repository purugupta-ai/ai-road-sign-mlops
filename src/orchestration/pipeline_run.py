"""One command for the whole pipeline.

    python -m src.orchestration.pipeline_run --stages data                       # Roboflow -> processed datasets
    python -m src.orchestration.pipeline_run --stages data,train,compare,register --profile full
    python -m src.orchestration.pipeline_run --stages data,train,compare --only-if-data-changed     # for schedules
    python -m src.orchestration.pipeline_run --stages compare --allow-test --legacy-single ... --legacy-stage1 ... --legacy-stage2 ...
"""
from __future__ import annotations

import argparse
import os
import sys

from src.orchestration.compare_run import legacy_argv
from src.orchestration.dashboards import prefect_api_url, prefect_server_up


def parse_args(argv=None) -> argparse.Namespace:
    from src.evaluation import legacy
    p = argparse.ArgumentParser(description="Run the MLOps pipeline")
    p.add_argument("--stages", default="data,train,compare,register", help="comma-separated: data, train, compare, register")
    p.add_argument("--profile", choices=["smoke", "full"], default="full")
    p.add_argument("--skip-ingest", action="store_true", help="do not contact Roboflow; use the raw data already on disk")
    p.add_argument("--force-data", action="store_true", help="rebuild the processed data even if nothing changed")
    p.add_argument("--only-if-data-changed", action="store_true", help="stop after the data stage when there is no new data")
    p.add_argument("--outputs-dir", default="", help="finished training outputs (Colab) instead of Kaggle")
    p.add_argument("--allow-test", action="store_true", help="also score the test split (once per set of weights)")
    p.add_argument("--tag", default="", help="compare/register this training run (default: the run just trained, else the newest full run)")
    p.add_argument("--approve", action="store_true", help="register stage: allow a better model to replace the production model")
    p.add_argument("--only-ids", default="", help="score only the images in this file (e.g. artifacts/reports/legacy_clean_ids.json)")
    legacy.add_arguments(p)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if prefect_server_up():
        os.environ["PREFECT_API_URL"] = prefect_api_url()
        print(f"Prefect dashboard: {prefect_api_url().removesuffix('/api')}")
    else:
        os.environ.pop("PREFECT_API_URL", None)
        print("Prefect server not running: the flow runs without a dashboard (start it with: python -m src.orchestration.dashboards)")
    from src.orchestration.pipeline_flow import pipeline_flow
    pipeline_flow(stages=[s.strip() for s in args.stages.split(",") if s.strip()], profile=args.profile,
                  skip_ingest=args.skip_ingest, force_data=args.force_data, only_if_data_changed=args.only_if_data_changed,
                  outputs_dir=args.outputs_dir, allow_test=args.allow_test, legacy_args=legacy_argv(args), only_ids=args.only_ids, approve=args.approve, tag=args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
