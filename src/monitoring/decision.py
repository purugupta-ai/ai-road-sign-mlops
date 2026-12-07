"""From a drift verdict to a retraining recommendation. A recommendation is never acted on by itself: it waits for a person (status pending_approval)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.validation.common import resolve, utc_now, write_text_atomic

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def count_new_labelled(folder: Path) -> int:
    folder = Path(folder)
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else 0


def model_age_days(registered_utc: str | None, now: datetime | None = None) -> float | None:
    if not registered_utc:
        return None
    now = now or datetime.now(timezone.utc)
    return (now - datetime.fromisoformat(registered_utc)).total_seconds() / 86400


def decide(drift: dict, mcfg: dict, new_labelled: int, age_days: float | None) -> dict:
    """reasons: why retraining is recommended (empty = nothing to do)."""
    rcfg, reasons = mcfg["retraining"], []
    if drift["status"] != "insufficient_data" and drift["share_drifted"] >= rcfg["drift_share"]:
        reasons.append(f"{drift['share_drifted']:.0%} of the features drifted ({', '.join(drift['drifted'])}); the limit is {rcfg['drift_share']:.0%}")
    if new_labelled >= rcfg["min_new_labelled_images"]:
        reasons.append(f"{new_labelled} new labelled pictures are waiting (limit {rcfg['min_new_labelled_images']})")
    if age_days is not None and age_days >= rcfg["max_model_age_days"]:
        reasons.append(f"the production model is {age_days:.0f} days old (limit {rcfg['max_model_age_days']})")
    return {"created_utc": utc_now(), "drift_status": drift["status"], "recommend_retrain": bool(reasons), "reasons": reasons,
            "new_labelled_images": new_labelled, "model_age_days": None if age_days is None else round(age_days, 1),
            "status": "pending_approval" if reasons else "none", "decided_by": None}


def save(decision: dict, mcfg: dict) -> Path:
    folder = resolve(mcfg["reference"]["out_dir"]) / "decisions"
    path = folder / f"decision_{decision['created_utc'].replace(':', '').replace('-', '')[:15]}.json"
    write_text_atomic(path, json.dumps(decision, indent=2))
    return path


def resolve_decision(path: Path, approve: bool, by: str) -> dict:
    """The person's answer. Only a pending recommendation can be answered, and only once."""
    decision = json.loads(Path(path).read_text(encoding="utf-8"))
    if decision["status"] != "pending_approval":
        raise ValueError(f"this decision is '{decision['status']}', not waiting for approval")
    decision.update(status="approved" if approve else "rejected", decided_by=by, decided_utc=utc_now())
    write_text_atomic(Path(path), json.dumps(decision, indent=2))
    return decision


def pending(mcfg: dict) -> list[Path]:
    folder = resolve(mcfg["reference"]["out_dir"]) / "decisions"
    found = []
    for path in sorted(folder.glob("decision_*.json")) if folder.is_dir() else []:
        if json.loads(path.read_text(encoding="utf-8")).get("status") == "pending_approval":
            found.append(path)
    return found
