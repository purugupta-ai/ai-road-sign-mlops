"""Read the API's prediction log (logs/predictions/predictions_YYYY-MM-DD.jsonl)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


def read_records(folder: Path, days: float | None = None, now: datetime | None = None, version: int | None = None,
                 alias: str | None = None) -> list[dict]:
    """Records of the last `days` days (all when None), optionally only one model version or alias. A damaged line is skipped, never fatal."""
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days) if days is not None else None
    out = []
    for path in sorted(Path(folder).glob("predictions_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                when = datetime.fromisoformat(record["time_utc"])
            except (ValueError, KeyError):
                continue
            if since is not None and when < since:
                continue
            if version is not None and record.get("version") != version:
                continue
            if alias is not None and record.get("alias") != alias:
                continue
            out.append(record)
    return out
