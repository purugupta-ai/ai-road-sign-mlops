"""Command line for the tuning experiment (see tune_flow.py).

    python -m src.orchestration.tune_run --imgsz 960
    python -m src.orchestration.tune_run --imgsz 960 --outputs-dir D:\\colab_outputs     # detectors trained by hand (Colab)
"""
from __future__ import annotations

import argparse
import os
import sys

from src.orchestration.dashboards import prefect_api_url, prefect_server_up


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Retrain the detectors at another image size and compare")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--base-tag", default="", help="run to compare with (default: the newest full run)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outputs-dir", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--resume", action="store_true", help="download the finished Kaggle kernel again instead of starting a new one")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if prefect_server_up():
        os.environ["PREFECT_API_URL"] = prefect_api_url()
        print(f"Prefect dashboard: {prefect_api_url().removesuffix('/api')}")
    else:
        os.environ.pop("PREFECT_API_URL", None)
        print("Prefect server not running: the flow runs without a dashboard (start it with: python -m src.orchestration.dashboards)")
    from src.orchestration.tune_flow import tune_flow
    tune_flow(imgsz=args.imgsz, base_tag=args.base_tag, seed=args.seed, outputs_dir=args.outputs_dir, tag=args.tag, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
