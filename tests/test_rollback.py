import json

import pytest

from src.registry import rollback, store

NAMES = {"arch1": "m-arch1", "arch2": "m-arch2"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(rollback, "resolve", lambda text: tmp_path / text)
    c = store.client_for(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    for name in NAMES.values():
        store.ensure_model(c, name, "test")
        for f1 in ("0.70", "0.78"):
            c.create_model_version(name, source=str(tmp_path), tags={"val_f1": f1})
    store.move_alias(c, "m-arch1", "production", 2)
    return c


def test_versions_list_shows_aliases_and_scores(client):
    rows = rollback.versions(client, "m-arch1")
    assert [(r["version"], r["aliases"], r["val_f1"]) for r in rows] == [(1, [], "0.70"), (2, ["production"], "0.78")]


def test_the_plan_names_both_versions_and_refuses_nonsense(client):
    assert rollback.plan(client, "m-arch1", "production", 1) == {"name": "m-arch1", "alias": "production", "from": 2, "to": 1}
    with pytest.raises(SystemExit, match="no version 9"):
        rollback.plan(client, "m-arch1", "production", 9)
    with pytest.raises(SystemExit, match="already holds"):
        rollback.plan(client, "m-arch1", "production", 2)


def test_a_rollback_moves_the_alias_writes_the_audit_line_and_deploys(client, tmp_path):
    wanted = []
    result = rollback.execute(client, NAMES, "arch1", "production", 1, {"enabled": True}, "tester",
                              run_deploy=lambda cfg, w: wanted.append(w) or {"ok": True})
    assert store.aliases_of(client, "m-arch1")["production"] == 1
    assert wanted == [{"production": {"name": "m-arch1", "version": 1}}] and result["deploy"]["ok"]
    lines = [json.loads(x) for x in (tmp_path / "artifacts/registry/rollbacks.jsonl").read_text().splitlines()]
    assert (lines[0]["event"], lines[0]["by"], lines[0]["from"], lines[0]["to"], lines[0]["model"]) == ("rollback", "tester", 2, 1, "arch1")
    assert (lines[1]["event"], lines[1]["ok"]) == ("deploy", True)


def test_no_deploy_only_moves_the_alias(client):
    result = rollback.execute(client, NAMES, "arch1", "production", 1, None, "tester", run_deploy=lambda *a: pytest.fail("must not deploy"))
    assert result["deploy"] is None and store.aliases_of(client, "m-arch1")["production"] == 1


def test_without_yes_nothing_changes(client, monkeypatch, capsys):
    monkeypatch.setattr(rollback.gates, "load_registry_config", lambda path: {"models": NAMES})
    monkeypatch.setattr(rollback, "default_uri", lambda s: str(client.tracking_uri))
    monkeypatch.setattr(rollback, "load_settings", lambda *a: {})
    assert rollback.main(["--model", "arch1", "--to", "1"]) == 0
    assert "Nothing was changed" in capsys.readouterr().out and store.aliases_of(client, "m-arch1")["production"] == 2
