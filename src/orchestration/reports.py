"""Show a finished report in the Prefect dashboard (flow run page, tab "Artifacts") instead of only printing its file path."""
from __future__ import annotations

import re
from pathlib import Path

MAX_CHARS = 400_000                     # Prefect refuses very large artifacts; our reports are about 10 KB


def artifact_key(prefix: str, name: str) -> str:
    """Prefect keys may only hold lowercase letters, digits and dashes."""
    return re.sub(r"[^a-z0-9]+", "-", f"{prefix}-{name}".lower()).strip("-")[:120]


def publish(path: str | Path, prefix: str, description: str = "") -> bool:
    """Attach the markdown file to the current flow run. Never raises: a missing server or file must not fail a pipeline."""
    path = Path(path)
    try:
        from prefect.artifacts import create_markdown_artifact
        text = path.read_text(encoding="utf-8")
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + "\n\n*(shortened: open the full file on disk)*"
        footer = f"\n\n---\n*File on disk: `{path}`*"
        create_markdown_artifact(markdown=text + footer, key=artifact_key(prefix, path.stem), description=description or path.name)
        return True
    except Exception as error:                                           # noqa: BLE001 - reporting is best effort
        print(f"(could not show {path.name} in the Prefect dashboard: {error})")
        return False
