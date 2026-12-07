"""Monitoring from the command line (the Prefect flow calls the same function).

    python -m src.monitoring.run --build-reference      # once, and after every promotion: what "normal" looks like
    python -m src.monitoring.run                        # compare the last 7 days of predictions with it, write the report and the retraining recommendation
    python -m src.monitoring.run --approve <decision.json> --by <name>     # answer a recommendation (or --reject)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

from src.monitoring import decision as dec
from src.monitoring import drift, features, logs, metrics_push, reference, report
from src.validation.common import resolve


def load_config(path: str = "configs/monitoring_config.yaml") -> dict:
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


def production_card(alias: str = "production") -> tuple[dict, int]:
    """(model card, version) of the model that is served, read through the registry."""
    from src.registry import store
    from src.serving.app import load_settings
    from src.tracking.mlflow_utils import default_uri, load_settings as mlflow_settings
    settings = load_settings()
    client = store.client_for(settings["registry"]["tracking_uri"] or default_uri(mlflow_settings()))
    from src.serving import engine
    for name in settings["registry"]["models"].values():
        try:
            number, folder, card = engine.fetch(client, name, alias, resolve(settings["registry"]["cache_dir"]))
            return card, number
        except engine.ModelUnavailable:
            continue
    raise reference.ReferenceError(f"the registry has no model with the alias '{alias}'")


def check(mcfg: dict, card: dict | None = None, now=None) -> dict:
    """Run one monitoring check. Returns {"drift", "decision", "decision_path", "report"}."""
    ref, meta = reference.load(mcfg)
    window = mcfg["logs"]["window_days"]
    records = logs.read_records(resolve(mcfg["logs"]["dir"]), days=window, now=now, version=meta["version"])
    current = features.frame_from_logs(records)
    result = drift.detect(ref, current, mcfg)
    age = dec.model_age_days((card or {}).get("registered_utc"), now)
    decision = dec.decide(result, mcfg, dec.count_new_labelled(resolve(mcfg["retraining"]["feedback_dir"])), age)
    folder = resolve(mcfg["reference"]["out_dir"]) / "reports" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    path = report.write_all(folder, result, decision, meta, window)
    saved = dec.save(decision, mcfg) if decision["recommend_retrain"] else None
    metrics_push.push(result, decision, len(dec.pending(mcfg)), mcfg.get("pushgateway", {}))
    if mcfg["evidently"]["enabled"] and result["status"] != "insufficient_data":
        report.evidently_html(ref, current, mcfg["drift"]["features"], folder / "evidently_drift.html")
    return {"drift": result, "decision": decision, "decision_path": str(saved) if saved else None, "report": str(path)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Monitoring: drift and retraining recommendation")
    p.add_argument("--build-reference", action="store_true")
    p.add_argument("--approve", metavar="DECISION_JSON")
    p.add_argument("--reject", metavar="DECISION_JSON")
    p.add_argument("--by", default="")
    args = p.parse_args(argv)
    mcfg = load_config()
    if args.approve or args.reject:
        if not args.by:
            print("Say who answers: --by <your name>")
            return 2
        done = dec.resolve_decision(Path(args.approve or args.reject), bool(args.approve), args.by)
        print(f"Decision {done['status']} by {done['decided_by']}")
        return 0
    card, version = production_card()
    if args.build_reference:
        frame = reference.build(card, version, mcfg)
        print(f"Reference built from {len(frame)} validation pictures (model version {version}).")
        return 0
    result = check(mcfg, card)
    print(f"Status: {result['drift']['status']}   drifted: {result['drift']['drifted'] or 'none'}")
    print(f"Retraining recommended: {result['decision']['recommend_retrain']}  {'; '.join(result['decision']['reasons'])}")
    print(f"Report: {result['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
