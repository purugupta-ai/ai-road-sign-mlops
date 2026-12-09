"""Put an earlier model version back into service.

    python -m src.registry.rollback --list                          every version of each model, which one holds which alias
    python -m src.registry.rollback --model arch1 --to 1             shows the plan only (nothing changes)
    python -m src.registry.rollback --model arch1 --to 1 --yes       moves the alias, then deploys it (bundle, Docker copy, API reload)

--alias defaults to production. --no-deploy moves the alias only. Every rollback is written to artifacts/registry/rollbacks.jsonl.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys

from src.registry import deploy, gates, store
from src.tracking.mlflow_utils import default_uri, load_settings
from src.validation.common import resolve, utc_now


def versions(client, name: str) -> list[dict]:
    aliases = store.aliases_of(client, name)
    rows = []
    for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
        tags = v.tags or {}
        rows.append({"version": int(v.version), "aliases": sorted(a for a, n in aliases.items() if n == int(v.version)),
                     "val_f1": tags.get("val_f1", ""), "run": tags.get("training_run", tags.get("tag", ""))})
    return rows


def plan(client, name: str, alias: str, target: int) -> dict:
    rows = versions(client, name)
    known = {r["version"] for r in rows}
    if target not in known:
        raise SystemExit(f"{name} has no version {target}. Versions: {sorted(known) or 'none'}")
    now = store.aliases_of(client, name).get(alias)
    if now == target:
        raise SystemExit(f"{name} v{target} already holds the alias '{alias}': nothing to do.")
    return {"name": name, "alias": alias, "from": now, "to": target}


def write_audit(entry: dict) -> None:
    path = resolve("artifacts/registry/rollbacks.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def execute(client, names: dict[str, str], arch: str, alias: str, target: int, deploy_cfg: dict | None, by: str, run_deploy=deploy.deploy) -> dict:
    name = names[arch]
    before = deploy.snapshot(client, names)
    step = plan(client, name, alias, target)
    store.move_alias(client, name, alias, target)
    after = deploy.snapshot(client, names)
    entry = {"time_utc": utc_now(), "by": by, **step, "model": arch}
    write_audit({**entry, "event": "rollback"})                          # written before the deployment: the alias has moved either way
    result = None
    if deploy_cfg is not None and deploy.changed(before, after):
        result = run_deploy(deploy_cfg, deploy.wanted_versions(after, names))
        write_audit({"time_utc": utc_now(), "by": by, "model": arch, "event": "deploy", "ok": result["ok"]})
    return {"entry": entry, "deploy": result}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Roll a registered model back to an earlier version")
    p.add_argument("--list", action="store_true")
    p.add_argument("--model", choices=["arch1", "arch2"])
    p.add_argument("--alias", default="production")
    p.add_argument("--to", type=int, help="the version that should hold the alias")
    p.add_argument("--yes", action="store_true", help="do it (without this only the plan is shown)")
    p.add_argument("--no-deploy", action="store_true")
    p.add_argument("--by", default=getpass.getuser())
    p.add_argument("--registry-config", default="configs/registry_config.yaml")
    args = p.parse_args(argv)
    rcfg = gates.load_registry_config(args.registry_config)
    names = {a: rcfg["models"][a] for a in ("arch1", "arch2")}
    client = store.client_for(default_uri(load_settings()))
    if args.list or not (args.model and args.to):
        for arch, name in names.items():
            print(f"\n{arch}: {name}")
            for r in versions(client, name):
                print(f"  v{r['version']}  aliases: {', '.join(r['aliases']) or '-':<22} val F1: {r['val_f1'] or '-':<8} {r['run']}")
        if not args.list:
            print("\nTo roll back:  python -m src.registry.rollback --model arch1 --to <version> --yes")
        return 0
    step = plan(client, names[args.model], args.alias, args.to)
    print(f"Plan: {step['name']}: alias '{step['alias']}' moves from v{step['from']} to v{step['to']}.")
    if not args.yes:
        print("Nothing was changed. Add --yes to do it.")
        return 0
    deploy_cfg = deploy.load_config()
    deploy_cfg = None if args.no_deploy or not deploy_cfg.get("enabled", True) else deploy_cfg
    done = execute(client, names, args.model, args.alias, args.to, deploy_cfg, args.by)
    print(f"Done: '{args.alias}' is now v{args.to}. Recorded in artifacts/registry/rollbacks.jsonl.")
    if done["deploy"] is None:
        print("The service was not told: run  python -m src.serving.run --export-bundle  and reload the API when you are ready.")
        return 0
    return 0 if done["deploy"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
