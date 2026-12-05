"""Command line for the pipeline and the dashboards.

    python -m src.orchestration.run --profile smoke
    python -m src.orchestration.run --profile full
    python -m src.orchestration.run --profile full --outputs-dir D:\\colab_outputs     # no Kaggle (manual Colab run)

If the Prefect server (python -m src.orchestration.dashboards) is running, the run appears in its
dashboard at http://127.0.0.1:4200; otherwise the flow still runs and prints to the console.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request

from src.orchestration.dashboards import prefect_api_url, prefect_server_up


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the training pipeline")
    p.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    p.add_argument("--outputs-dir", default="", help="finished outputs from Colab or a manual Kaggle run (skips Kaggle)")
    p.add_argument("--check", action="store_true", help="only check data, credentials and the Kaggle login, then stop")
    p.add_argument("--resume", action="store_true", help="the Kaggle run already finished: only download its outputs, then import and evaluate")
    p.add_argument("--tag", default="", help="name of this run (default: profile and time)")
    return p.parse_args(argv)


def check(skip_kaggle: bool) -> int:
    from src.orchestration import kaggle_runner as kr, pipeline as pl
    problems = pl.preflight(not skip_kaggle)
    if not problems and not skip_kaggle:
        try:
            kr.get_api()
        except Exception as error:                                         # noqa: BLE001 - shown to the person as text
            problems.append(f"Kaggle login failed: {error}")
    for problem in problems:
        print("PROBLEM:", problem)
    print("Ready to run." if not problems else "Fix the problems above, then run again.")
    return 1 if problems else 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check:
        return check(bool(args.outputs_dir))
    if prefect_server_up():
        os.environ["PREFECT_API_URL"] = prefect_api_url()                  # the run shows up in the dashboard
        print(f"Prefect dashboard: {prefect_api_url().removesuffix('/api')}")
    else:
        os.environ.pop("PREFECT_API_URL", None)
        print("Prefect server not running: the flow runs without a dashboard (start it with: python -m src.orchestration.dashboards)")
    from src.orchestration.flow import training_flow
    training_flow(profile=args.profile, outputs_dir=args.outputs_dir, tag=args.tag, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
