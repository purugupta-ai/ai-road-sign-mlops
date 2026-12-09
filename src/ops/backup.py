"""Backup of what Git and DVC do not hold: the MLflow database, the model files, the registry bundle and the reports.

    python -m src.ops.backup             full backup (database copy, changed files, DVC push)
    python -m src.ops.backup --status    when the last backup was made
    python -m src.ops.backup --db-only   only the dated copy of the MLflow database (used automatically right before a promotion is deployed)

Where it goes and what it copies: configs/backup_config.yaml. Only new or changed files are copied, nothing is ever deleted from the backup,
so running it often is cheap. The data is backed up by DVC (`dvc push`), which runs at the end.

Restore (everything stopped, destination reachable):
    copy <destination>\\databases\\mlflow_<time>.db over mlflow\\mlflow.db, copy <destination>\\files\\mlruns back to mlruns, then `dvc pull`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import yaml

from src.validation.common import resolve, utc_now

STAMP = "%Y%m%d_%H%M%S"


def load_config(path: str = "configs/backup_config.yaml") -> dict:
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


class BackupError(Exception):
    pass


def destination(cfg: dict) -> Path:
    dest = Path(cfg["destination"])
    drive = dest.drive
    if drive and not Path(drive + "/").exists():
        raise BackupError(f"the backup drive {drive} is not available: connect it and run the backup again")
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise BackupError(f"cannot write to {dest}: {error}") from error
    return dest


def snapshot_database(cfg: dict, source: Path | None = None, now: float | None = None) -> str:
    """A consistent dated copy of mlflow.db (the sqlite backup API is safe while MLflow is writing), then the oldest copies are removed."""
    source = source or resolve("mlflow/mlflow.db")
    if not source.is_file():
        raise BackupError(f"{source} not found")
    folder = destination(cfg) / "databases"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"mlflow_{time.strftime(STAMP, time.localtime(now))}.db"
    reader = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    writer = sqlite3.connect(target)
    try:
        reader.backup(writer)
    finally:
        writer.close()
        reader.close()
    copies = sorted(folder.glob("mlflow_*.db"))
    for old in copies[:max(0, len(copies) - int(cfg.get("keep_databases", 10)))]:
        old.unlink()
    return f"{target.name} ({target.stat().st_size // 1024} KB)"


def mirror(source: Path, target: Path) -> tuple[int, int]:
    """Copy new or changed files (different size or newer) from source to target. Returns (files copied, bytes copied). Never deletes."""
    copied = size = 0
    if source.is_file():
        files = [(source, target)]
    elif source.is_dir():
        files = [(f, target / f.relative_to(source)) for f in source.rglob("*") if f.is_file()]
    else:
        return 0, 0
    for src, dst in files:
        info = src.stat()
        if dst.exists() and dst.stat().st_size == info.st_size and dst.stat().st_mtime >= info.st_mtime - 2:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        size += info.st_size
    return copied, size


def dvc_push() -> str:
    try:
        done = subprocess.run(["dvc", "push"], cwd=resolve("."), capture_output=True, text=True, timeout=1800, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"not done ({error.__class__.__name__}: {error})"
    return "in sync" if done.returncode == 0 else "failed: " + "\n".join((done.stdout + done.stderr).strip().splitlines()[-3:])


def run(cfg: dict, say=print, push=dvc_push) -> dict:
    dest = destination(cfg)
    report = {"generated_utc": utc_now(), "destination": str(dest), "database": snapshot_database(cfg), "folders": {}, "env": "not included", "dvc": "not done"}
    say(f"database copy: {report['database']}")
    total_files = total_bytes = 0
    for folder in cfg.get("folders", []):
        files, size = mirror(resolve(folder), dest / "files" / folder)
        report["folders"][folder] = {"files_copied": files, "mb_copied": round(size / 1e6, 1)}
        total_files, total_bytes = total_files + files, total_bytes + size
        say(f"{folder}: {files} new or changed files ({size / 1e6:.1f} MB)")
    if cfg.get("include_env", False) and resolve(".env").is_file():
        (dest / "secrets").mkdir(exist_ok=True)
        shutil.copy2(resolve(".env"), dest / "secrets" / ".env")
        report["env"] = "copied"
    if cfg.get("dvc_push", True):
        report["dvc"] = push()
        say(f"DVC data: {report['dvc']}")
    report["files_copied"], report["mb_copied"] = total_files, round(total_bytes / 1e6, 1)
    (dest / "last_backup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def status(cfg: dict) -> tuple[bool, str]:
    path = Path(cfg["destination"]) / "last_backup.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, f"no backup yet in {cfg['destination']} (or the drive is not connected)"
    age_days = (time.time() - path.stat().st_mtime) / 86400
    return True, f"last backup {age_days:.1f} days ago ({data.get('generated_utc')}), DVC: {data.get('dvc')}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Back up the MLflow database, model files and reports")
    p.add_argument("--status", action="store_true")
    p.add_argument("--db-only", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config()
    try:
        if args.status:
            ok, text = status(cfg)
            print(text)
            return 0 if ok else 1
        if args.db_only:
            print("database copy: " + snapshot_database(cfg))
            return 0
        report = run(cfg)
    except BackupError as error:
        print(f"ERROR: {error}")
        return 1
    print(f"Backup finished: {report['files_copied']} files ({report['mb_copied']} MB) -> {report['destination']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
