"""Read what the monitoring check wrote (artifacts/monitoring). Pure functions, no Streamlit."""
from __future__ import annotations

import json
from pathlib import Path


def latest_report(folder: Path) -> tuple[dict, Path] | None:
    """(report json, its folder) of the newest check, or None when nothing was checked yet."""
    reports = sorted((Path(folder) / "reports").glob("*/monitoring_report.json")) if (Path(folder) / "reports").is_dir() else []
    if not reports:
        return None
    return json.loads(reports[-1].read_text(encoding="utf-8")), reports[-1].parent


def history(folder: Path, last: int = 30) -> list[dict]:
    """One row per past check: when, status, drifted share, pictures."""
    rows = []
    for path in sorted((Path(folder) / "reports").glob("*/monitoring_report.json"))[-last:] if (Path(folder) / "reports").is_dir() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"checked": path.parent.name, "status": data["drift"]["status"], "share_drifted": data["drift"]["share_drifted"],
                     "pictures": data["drift"]["n_current"], "retraining_recommended": data["decision"]["recommend_retrain"]})
    return rows


def decisions(folder: Path) -> list[dict]:
    found = []
    for path in sorted((Path(folder) / "decisions").glob("decision_*.json")) if (Path(folder) / "decisions").is_dir() else []:
        found.append({"file": path.name, **json.loads(path.read_text(encoding="utf-8"))})
    return found
