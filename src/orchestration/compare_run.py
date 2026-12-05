"""Command line for the Phase 8 comparison flow (see compare_flow.py)."""
from __future__ import annotations

import argparse
import os
import sys

from src.orchestration.dashboards import prefect_api_url, prefect_server_up


def parse_args(argv=None) -> argparse.Namespace:
    from src.evaluation import legacy
    p = argparse.ArgumentParser(description="Run the Phase 8 comparison")
    p.add_argument("--tag", default="", help="training run to compare (default: the newest full run)")
    p.add_argument("--allow-test", action="store_true", help="also score the test split (once per set of weights)")
    p.add_argument("--force-rescore", action="store_true")
    p.add_argument("--bootstrap", type=int, default=2000)
    legacy.add_arguments(p)
    return p.parse_args(argv)


def legacy_argv(args: argparse.Namespace) -> list[str]:
    out = []
    for flag, value in (("--legacy-single", args.legacy_single), ("--legacy-stage1", args.legacy_stage1),
                        ("--legacy-stage2", args.legacy_stage2), ("--legacy-class-map", args.legacy_class_map),
                        ("--legacy-imgsz", args.legacy_imgsz)):
        if value:
            out += [flag, str(value)]
    if args.legacy_image_size != 224:
        out += ["--legacy-image-size", str(args.legacy_image_size)]
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    if prefect_server_up():
        os.environ["PREFECT_API_URL"] = prefect_api_url()
        print(f"Prefect dashboard: {prefect_api_url().removesuffix('/api')}")
    else:
        os.environ.pop("PREFECT_API_URL", None)
        print("Prefect server not running: the flow runs without a dashboard (start it with: python -m src.orchestration.dashboards)")
    from src.orchestration.compare_flow import comparison_flow
    comparison_flow(tag=args.tag, allow_test=args.allow_test, force_rescore=args.force_rescore,
                    bootstrap=args.bootstrap, legacy_args=legacy_argv(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
