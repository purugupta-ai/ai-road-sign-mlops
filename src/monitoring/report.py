"""Write the monitoring report (markdown + json, and the Evidently HTML report when enabled)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.validation.common import write_text_atomic

ICON = {"ok": "ok", "warn": "WARN", "alert": "DRIFT", "insufficient_data": "too little data"}


def markdown(drift: dict, decision: dict, meta: dict, window_days: float) -> str:
    out = ["# Monitoring report", "",
           f"- Status: **{drift['status'].upper()}**",
           f"- Reference: validation predictions of `{meta['model_id']}` (version {meta['version']}, confidence {meta['operating_confidence']:.2f}, {drift['n_reference']} pictures)",
           f"- Live window: last {window_days:g} days, {drift['n_current']} pictures", ""]
    if drift["status"] == "insufficient_data":
        out += [f"No verdict: {drift['reason']}.", ""]
    else:
        out += ["## Features", "", "| feature | test | reference mean | current mean | PSI | p-value | result |", "|---|---|---|---|---|---|---|"]
        for name, f in drift["features"].items():
            out.append(f"| {name} | {f['test']} | {f.get('reference_mean', '-')} | {f.get('current_mean', '-')} | {f.get('psi', '-')} | {f.get('p_value', '-')} | {ICON[f['status']]} |")
        out += ["", f"{len(drift['drifted'])} feature(s) drifted ({drift['share_drifted']:.0%}).", ""]
        if drift["service"]:
            out += ["## Service", "", "| check | value | limit | result |", "|---|---|---|---|"]
            for name, s in drift["service"].items():
                out.append(f"| {name} | {s['value']} | {s['limit']} | {ICON[s['status']]} |")
            out.append("")
    out += ["## Retraining", ""]
    if decision["recommend_retrain"]:
        out += ["**Retraining is recommended.** It waits for approval; nothing is retrained automatically.", ""] + [f"- {r}" for r in decision["reasons"]]
    else:
        out.append("No retraining needed.")
    out += ["", f"New labelled pictures waiting: {decision['new_labelled_images']}.", ""]
    return "\n".join(out)


def evidently_html(reference: pd.DataFrame, current: pd.DataFrame, columns: dict, path: Path) -> bool:
    """Evidently's standard drift report. Best effort: monitoring must not fail because a report library did."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
        numeric = [c for c, k in columns.items() if k == "numeric"]
        categorical = [c for c, k in columns.items() if k == "binary"]
        definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
        snapshot = Report([DataDriftPreset()]).run(Dataset.from_pandas(current[numeric + categorical], data_definition=definition),
                                                   Dataset.from_pandas(reference[numeric + categorical], data_definition=definition))
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(path))
        return True
    except Exception as error:                                           # noqa: BLE001
        print(f"(Evidently report skipped: {error})")
        return False


def write_all(folder: Path, drift: dict, decision: dict, meta: dict, window_days: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_text_atomic(folder / "monitoring_report.md", markdown(drift, decision, meta, window_days))
    write_text_atomic(folder / "monitoring_report.json", json.dumps({"drift": drift, "decision": decision, "reference": meta}, indent=2))
    return folder / "monitoring_report.md"
