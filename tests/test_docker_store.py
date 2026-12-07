import sqlite3

from src.tracking import docker_store


def make_store(root):
    store = root / "mlflow"
    store.mkdir()
    con = sqlite3.connect(store / "mlflow.db")
    con.executescript("CREATE TABLE runs(artifact_uri TEXT); CREATE TABLE experiments(artifact_location TEXT); CREATE TABLE model_versions(source TEXT);")
    uri = store.resolve().as_uri()
    con.execute("INSERT INTO runs VALUES (?)", (f"{uri}/artifacts/1/abc/artifacts",))
    con.execute("INSERT INTO runs VALUES (?)", (f"{store.resolve().as_posix()}/artifacts/1/def/artifacts",))
    con.execute("INSERT INTO runs VALUES ('s3://elsewhere/x')")
    con.execute("INSERT INTO experiments VALUES (?)", (f"{uri}/artifacts/1",))
    con.execute("INSERT INTO model_versions VALUES (?)", (f"{uri}/artifacts/1/abc/artifacts/model",))
    con.commit()
    con.close()
    return store


def values(db, table, column):
    con = sqlite3.connect(db)
    try:
        return [r[0] for r in con.execute(f"SELECT {column} FROM {table} ORDER BY rowid")]
    finally:
        con.close()


def test_the_copy_points_into_the_container_and_the_original_is_untouched(tmp_path):
    store = make_store(tmp_path)
    before = values(store / "mlflow.db", "runs", "artifact_uri")
    result = docker_store.prepare(store, tmp_path / "docker_state")
    assert result["paths_rewritten"] == 4
    copy = tmp_path / "docker_state" / "mlflow.db"
    assert values(copy, "runs", "artifact_uri") == ["file:///mlflow/artifacts/1/abc/artifacts", "/mlflow/artifacts/1/def/artifacts", "s3://elsewhere/x"]
    assert values(copy, "model_versions", "source") == ["file:///mlflow/artifacts/1/abc/artifacts/model"]
    assert values(store / "mlflow.db", "runs", "artifact_uri") == before


def test_preparing_again_replaces_the_copy(tmp_path):
    store = make_store(tmp_path)
    docker_store.prepare(store, tmp_path / "s")
    assert docker_store.prepare(store, tmp_path / "s")["paths_rewritten"] == 4


def test_a_store_that_does_not_exist_is_explained(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError, match="nothing has been tracked"):
        docker_store.prepare(tmp_path, tmp_path / "x")


def test_windows_style_paths_in_the_mlruns_folder_are_rewritten(tmp_path):
    store = make_store(tmp_path)
    mlruns = tmp_path / "mlruns"
    mlruns.mkdir()
    con = sqlite3.connect(store / "mlflow.db")
    con.execute("INSERT INTO runs VALUES (?)", (f"file:{mlruns.resolve().as_posix()}/1/abc/artifacts",))
    con.execute("INSERT INTO model_versions VALUES (?)", (f"file:{mlruns.resolve().as_posix()}/7/def/artifacts/model",))
    con.commit()
    con.close()
    docker_store.prepare(store, tmp_path / "s")
    copy = tmp_path / "s" / "mlflow.db"
    assert "file:///mlruns/1/abc/artifacts" in values(copy, "runs", "artifact_uri")
    assert "file:///mlruns/7/def/artifacts/model" in values(copy, "model_versions", "source")
