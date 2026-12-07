"""Run the monitoring flow once, shown in the Prefect dashboard.

    python -m src.orchestration.monitoring_run
    python -m src.orchestration.monitoring_run --no-wait        # report only, do not pause for an approval
"""
from __future__ import annotations

import argparse
import os
import sys

from src.orchestration.dashboards import prefect_api_url, prefect_server_up


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Drift check and retraining recommendation")
    p.add_argument("--no-wait", action="store_true", help="do not pause for an approval")
    p.add_argument("--rebuild-reference", action="store_true")
    args = p.parse_args(argv)
    if prefect_server_up():
        os.environ["PREFECT_API_URL"] = prefect_api_url()
    else:
        os.environ.pop("PREFECT_API_URL", None)
        print("Prefect server not running: no dashboard (start it with: python -m src.orchestration.dashboards)")
    from prefect.settings import PREFECT_API_URL, temporary_settings

    from src.orchestration.monitoring_flow import monitoring_flow
    with temporary_settings({PREFECT_API_URL: os.environ["PREFECT_API_URL"]} if "PREFECT_API_URL" in os.environ else {}):
        result = monitoring_flow(wait_for_approval=not args.no_wait, rebuild_reference=args.rebuild_reference)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
