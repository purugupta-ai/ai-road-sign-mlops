"""Small shared helpers for the validation stage."""
from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Generated output is not "code": changes there must not mark the working tree as dirty
_DIRTY_IGNORE = [":(exclude)artifacts", ":(exclude)logs"]


def resolve(path_text: str) -> Path:
    """Relative paths are relative to the project root."""
    p = Path(path_text)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path_text: str = "configs/data_config.yaml") -> dict:
    return yaml.safe_load(resolve(path_text).read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info() -> dict:
    """Record which code produced a result: the commit, and whether the code had uncommitted changes.

    Files under artifacts/ and logs/ are ignored for the 'dirty' flag, because reports are
    written there by the pipeline itself.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=10).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", ".", *_DIRTY_IGNORE],
                                cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        return {"git_commit": commit or None, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file and rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)