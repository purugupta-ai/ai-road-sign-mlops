import json
import os
import sqlite3
import time

import pytest

from src.ops import backup


@pytest.fixture
def world(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "mlflow").mkdir(parents=True)
    (project / "mlruns" / "1").mkdir(parents=True)
    (project / "mlruns" / "1" / "weights.pt").write_bytes(b"weights" * 100)
    (project / "configs").mkdir()
    (project / "configs" / "a.yaml").write_text("a: 1")
    con = sqlite3.connect(project / "mlflow" / "mlflow.db")
    con.execute("create table t (x)")
    con.execute("insert into t values (1)")
    con.commit()
    con.close()
    (project / ".env").write_text("SECRET=1")
    monkeypatch.setattr(backup, "resolve", lambda text: project / text)
    cfg = {"destination": str(tmp_path / "drive" / "backup"), "keep_databases": 2, "folders": ["mlruns", "configs", "missing_folder"], "include_env": False, "dvc_push": True}
    return project, cfg


def test_the_database_copy_is_consistent_and_old_copies_are_pruned(world):
    project, cfg = world
    for i in range(4):
        backup.snapshot_database(cfg, now=1_700_000_000 + i * 60)
    copies = sorted((backup.Path(cfg["destination"]) / "databases").glob("mlflow_*.db"))
    assert len(copies) == 2
    assert sqlite3.connect(copies[-1]).execute("select x from t").fetchone() == (1,)


def test_only_new_or_changed_files_are_copied_and_nothing_is_deleted(world):
    project, cfg = world
    dest = backup.Path(cfg["destination"]) / "files" / "mlruns"
    assert backup.mirror(project / "mlruns", dest)[0] == 1
    assert backup.mirror(project / "mlruns", dest) == (0, 0)                        # unchanged: nothing copied
    (project / "mlruns" / "1" / "weights.pt").write_bytes(b"new weights" * 100)
    assert backup.mirror(project / "mlruns", dest)[0] == 1                           # changed: copied again
    (project / "mlruns" / "1" / "weights.pt").unlink()
    backup.mirror(project / "mlruns", dest)
    assert (dest / "1" / "weights.pt").exists()                                      # deleted at the source, still in the backup
    assert backup.mirror(project / "nothing", dest) == (0, 0)


def test_a_full_backup_writes_a_report_and_runs_dvc_last(world):
    project, cfg = world
    said = []
    report = backup.run(cfg, say=said.append, push=lambda: "in sync")
    dest = backup.Path(cfg["destination"])
    assert report["dvc"] == "in sync" and report["files_copied"] == 2 and report["env"] == "not included"
    assert json.loads((dest / "last_backup.json").read_text())["destination"] == str(dest)
    assert (dest / "files" / "configs" / "a.yaml").exists() and not (dest / "secrets").exists()
    assert any("DVC data: in sync" in line for line in said)
    ok, text = backup.status(cfg)
    assert ok and "days ago" in text and "in sync" in text


def test_the_env_file_is_copied_only_when_asked(world):
    project, cfg = world
    backup.run({**cfg, "include_env": True, "dvc_push": False}, say=lambda s: None)
    assert (backup.Path(cfg["destination"]) / "secrets" / ".env").read_text() == "SECRET=1"


def test_a_missing_drive_is_a_clear_error_not_a_crash(world, monkeypatch):
    project, cfg = world
    cfg = {**cfg, "destination": "Q:/Backups/x"}
    if os.name != "nt":                                                              # drive letters only exist on Windows
        pytest.skip("drive letters are a Windows concept")
    with pytest.raises(backup.BackupError, match="not available"):
        backup.destination(cfg)


def test_status_before_any_backup_says_so(world):
    project, cfg = world
    ok, text = backup.status(cfg)
    assert not ok and "no backup yet" in text


def test_the_real_configuration_is_valid():
    cfg = backup.yaml.safe_load(open("configs/backup_config.yaml", encoding="utf-8"))
    assert cfg["destination"] and cfg["keep_databases"] >= 1 and "mlruns" in cfg["folders"]
