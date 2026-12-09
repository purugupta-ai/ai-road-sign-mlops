"""After a promotion: put the new model in front of the users, and prove it.

A promotion only moves an alias in the MLflow registry. The running API (in Docker) reads an exported bundle, so someone had to
export it, refresh the MLflow copy that Docker shows, and reload the API. This does those steps, in this order:

    1. snapshot of the MLflow database (a backup that exists before anything changes)
    2. export the bundle         python -m src.serving.run --export-bundle   (in its own process: the models are loaded there, not here)
    3. refresh the Docker copy   python -m src.tracking.docker_store
    4. reload the API            POST /reload, then GET /models must show exactly the versions the registry says

A step that fails never undoes the promotion and never stops the next steps from being reported: the old model keeps serving until the
bundle is replaced, and the result says which step failed. When the API is not running the reload is skipped (it reads the bundle when it starts).
Settings and the off switch (`enabled: false`): configs/deploy_config.yaml.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

from src.validation.common import PROJECT_ROOT, resolve, utc_now

SERVED = ("production", "challenger")
DEFAULTS = {"enabled": True, "bundle": True, "docker_copy": True, "backup": True, "reload_url": "http://127.0.0.1:8000", "timeout_seconds": 900}


def load_config(path: str = "configs/deploy_config.yaml") -> dict:
    """The settings file merged over the defaults (a missing file means all defaults)."""
    import yaml
    try:
        found = yaml.safe_load(resolve(path).read_text(encoding="utf-8")) or {}
    except OSError:
        found = {}
    return {**DEFAULTS, **found}


def snapshot(client, names: dict[str, str]) -> dict[str, dict[str, int]]:
    """{architecture: {alias: version}} for the aliases the API serves."""
    from src.registry import store
    return {arch: {a: v for a, v in store.aliases_of(client, name).items() if a in SERVED} for arch, name in names.items()}


def changed(before: dict, after: dict) -> bool:
    return before != after


def wanted_versions(after: dict, names: dict[str, str]) -> dict[str, dict]:
    """alias -> the registered model and version that must be served."""
    wanted = {}
    for arch, aliases in after.items():
        for alias, version in aliases.items():
            wanted[alias] = {"name": names[arch], "version": int(version)}
    return wanted


# ----------------------------------------------------------------------------- the steps
def run_module(args: list[str], timeout: int) -> tuple[bool, str]:
    done = subprocess.run([sys.executable, "-m", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout, check=False,
                          env={**os.environ, "PYTHONUTF8": "1"})
    tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-4:])
    return done.returncode == 0, tail


def call_api(url: str, method: str = "GET", key: str | None = None, timeout: float = 120) -> tuple[int, dict]:
    request = urllib.request.Request(url, method=method, headers={"X-API-Key": key} if key else {}, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def api_key() -> str | None:
    return os.environ.get("ROAD_SIGN_API_KEY") or None


def reload_and_verify(cfg: dict, wanted: dict[str, dict], call=call_api) -> tuple[str, str]:
    """('ok'|'skipped'|'failed', detail)."""
    base = cfg["reload_url"].rstrip("/")
    try:
        call(base + "/health", "GET", None, 10)
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return "skipped", f"the API at {base} is not running; it reads the new bundle when it starts"
    try:
        call(base + "/reload", "POST", api_key(), cfg.get("timeout_seconds", 900))
        _, served = call(base + "/models", "GET", None, 30)
    except urllib.error.HTTPError as error:
        return "failed", f"the API answered HTTP {error.code} ({'set ROAD_SIGN_API_KEY' if error.code in (401, 403) else error.reason})"
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
        return "failed", f"the API did not answer: {error}"
    wrong = [f"{alias}: serves v{served.get(alias, {}).get('version')} instead of v{w['version']}" for alias, w in wanted.items()
             if str(served.get(alias, {}).get("version")) != str(w["version"])]
    return ("failed", "; ".join(wrong)) if wrong else ("ok", ", ".join(f"{a} v{w['version']}" for a, w in wanted.items()))


def deploy(cfg: dict, wanted: dict[str, dict], run=run_module, backup=None, refresh=None, call=call_api, say=print) -> dict:
    """Run the steps; returns {"steps": [{"step", "status", "detail"}], "ok": bool}. Never raises."""
    cfg = {**DEFAULTS, **cfg}
    steps = []

    def record(step: str, status: str, detail: str = "") -> None:
        steps.append({"step": step, "status": status, "detail": detail})
        say(f"deploy: {step}: {status}" + (f" ({detail})" if detail else ""))

    def attempt(step: str, enabled: bool, action) -> None:
        if not enabled:
            record(step, "skipped", "switched off in configs/registry_config.yaml")
            return
        try:
            status, detail = action()
        except Exception as error:                                         # noqa: BLE001 - one failing step must not hide the others
            status, detail = "failed", f"{error.__class__.__name__}: {error}"
        record(step, status, detail)

    timeout = int(cfg.get("timeout_seconds", 900))
    attempt("backup of the MLflow database", cfg.get("backup", True), lambda: (backup or default_backup)())
    def export() -> tuple[str, str]:
        ok, text = run(["src.serving.run", "--export-bundle"], timeout)
        return ("ok" if ok else "failed"), text
    attempt("export the model bundle", cfg.get("bundle", True), export)
    attempt("refresh the MLflow copy for Docker", cfg.get("docker_copy", True), lambda: (refresh or default_refresh)())
    attempt("reload the API and check its versions", True, lambda: reload_and_verify(cfg, wanted, call))
    ok = all(s["status"] in ("ok", "skipped") for s in steps)
    return {"generated_utc": utc_now(), "wanted": wanted, "steps": steps, "ok": ok}


def default_backup() -> tuple[str, str]:
    from src.ops import backup
    result = backup.snapshot_database(backup.load_config())
    return "ok", str(result)


def default_refresh() -> tuple[str, str]:
    from src.tracking import docker_store
    if not resolve("docker/state").exists():
        return "skipped", "no docker/state folder (the Docker MLflow copy was never made)"
    result = docker_store.prepare(resolve("mlflow"), resolve("docker/state/mlflow"))
    return "ok", f"{result['paths_rewritten']} paths rewritten"


def markdown(result: dict, reason: str) -> str:
    rows = "\n".join(f"| {s['step']} | {s['status']} | {s['detail'].replace(chr(10), ' ')} |" for s in result["steps"])
    wanted = ", ".join(f"{a}: {w['name']} v{w['version']}" for a, w in result["wanted"].items()) or "none"
    verdict = "The new model is serving." if result["ok"] else "**A step failed.** The previous model keeps serving until it is fixed; see the table."
    return f"# Deployment after promotion\n\n- When (UTC): {result['generated_utc']}\n- Why: {reason}\n- Served versions wanted: {wanted}\n\n{verdict}\n\n| step | result | detail |\n|---|---|---|\n{rows}\n"
