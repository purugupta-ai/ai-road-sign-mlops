"""A copy of the project's MLflow store whose artifact paths work inside a Linux container.

The registry on this laptop stores Windows paths (file:///D:/.../mlflow/artifacts/...). The MLflow container sees the same folder at /mlflow,
so this copies mlflow.db to docker/state/mlflow/ and rewrites the paths in the COPY (the mlflow folder becomes /mlflow, the mlruns folder /mlruns). The real store is never changed.

    python -m src.tracking.docker_store          # run again after new runs or promotions, then: docker compose --profile mlops up -d
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from src.validation.common import resolve

PATH_COLUMNS = (("runs", "artifact_uri"), ("experiments", "artifact_location"), ("model_versions", "source"))



def host_prefixes(store_dir: Path) -> list[str]:
    """Every way the store folder can be written into the database."""
    store = store_dir.resolve()
    forms = {store.as_uri(), store.as_posix(), str(store), store.as_uri().replace("file:///", "file:/"), "file:" + store.as_posix()}
    return sorted(forms, key=len, reverse=True)


def rewrite(db: Path, prefixes: list[str], container_root: str) -> int:
    changed = 0
    con = sqlite3.connect(db)
    try:
        existing = {t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table, column in PATH_COLUMNS:
            if table not in existing:
                continue
            for old in prefixes:
                is_uri = old.startswith("file:")
                new = ("file://" + container_root) if is_uri else container_root
                cur = con.execute(f"UPDATE {table} SET {column} = ? || substr({column}, ?) WHERE {column} LIKE ?", (new, len(old) + 1, old.replace("%", "\\%") + "%"))
                changed += cur.rowcount
        con.commit()
    finally:
        con.close()
    return changed


def prepare(store_dir: Path, dst_dir: Path, container_root: str = "/mlflow", mlruns_dir: Path | None = None, mlruns_root: str = "/mlruns") -> dict:
    src = store_dir / "mlflow.db"
    if not src.is_file():
        raise FileNotFoundError(f"{src} not found: nothing has been tracked yet")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "mlflow.db"
    # the sqlite backup API makes a consistent copy even while MLflow is writing to the original
    source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    # runs and models keep their files in the mlruns folder next to the store (file:D:/.../mlruns/...), so both folders are mapped
    mlruns = mlruns_dir if mlruns_dir is not None else store_dir.parent / "mlruns"
    changed = rewrite(dst, host_prefixes(store_dir), container_root) + rewrite(dst, host_prefixes(mlruns), mlruns_root)
    return {"database": str(dst), "paths_rewritten": changed}


def main() -> int:
    store = resolve("mlflow")
    result = prepare(store, resolve("docker/state/mlflow"))
    print(f"Copy of the MLflow store: {result['database']}  ({result['paths_rewritten']} paths rewritten for the container)")
    print("The container shows runs and registered models; new training still writes to the normal store.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
