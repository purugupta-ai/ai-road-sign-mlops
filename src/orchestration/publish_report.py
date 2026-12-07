"""Show an existing report file in the Prefect dashboard (flow run page, tab "Artifacts").

    python -m src.orchestration.publish_report artifacts\\reports\\comparison\\phase8_comparison_<tag>_val_only.md
"""
from __future__ import annotations

import argparse
import os
import sys

from prefect import flow
from prefect.settings import PREFECT_API_URL, temporary_settings

from src.orchestration import reports
from src.orchestration.dashboards import prefect_api_url, prefect_server_up


@flow(name="show-report", log_prints=True)
def show_report_flow(path: str, label: str = "report") -> bool:
    return reports.publish(path, label, f"report {path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Show a report file in the Prefect dashboard")
    p.add_argument("path")
    p.add_argument("--label", default="report")
    args = p.parse_args(argv)
    if not prefect_server_up():
        print("The Prefect server is not running. Start it with: python -m src.orchestration.dashboards")
        return 1
    os.environ["PREFECT_API_URL"] = prefect_api_url()
    with temporary_settings({PREFECT_API_URL: prefect_api_url()}):       # Prefect read its settings at import: set the server explicitly
        ok = show_report_flow(args.path, args.label)
    print(f"Open {prefect_api_url().removesuffix('/api')} -> Runs -> the 'show-report' run -> Artifacts" if ok else "Could not publish the report.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
