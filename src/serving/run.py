"""Start the prediction service.

    python -m src.serving.run                       # http://127.0.0.1:8000  and the documentation at /docs
    python -m src.serving.run --port 8010
    python -m src.serving.run --export production   # only download the model version into the cache
    python -m src.serving.run --export-bundle       # every served alias into the cache plus aliases.json: the folder Docker mounts
"""
from __future__ import annotations

import argparse
import logging
import sys

from src.serving.app import create_app, load_settings


def export_bundle(settings: dict) -> int:
    """Copy what the service serves out of the registry into the cache folder and record which version holds which alias.
    The folder is then self-contained: a container reads it without any MLflow store (see docs/phase12_runbook.md)."""
    from src.serving import engine
    from src.validation.common import resolve
    reg = settings["registry"]
    app = create_app(settings)
    entries = {}
    for alias in [reg["default_alias"], *reg.get("other_aliases", [])]:
        try:
            model = app.state.service.get(alias)
        except Exception as error:                                           # noqa: BLE001 - a missing challenger is normal
            print(f"{alias}: not exported ({getattr(error, 'detail', error)})")
            continue
        entries[alias] = {"arch": model.arch, "name": model.name, "version": model.version}
        print(f"{alias}: {model.name} v{model.version} ({model.arch})")
    if reg["default_alias"] not in entries:
        print(f"Nothing exported: there is no '{reg['default_alias']}' model in the registry.")
        return 1
    path = engine.write_bundle_aliases(resolve(reg["cache_dir"]), entries)
    print(f"Bundle written: {path.parent}  ({len(entries)} model(s))")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Road sign prediction service")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--export", metavar="ALIAS", help="download this alias into the cache and stop")
    p.add_argument("--export-bundle", action="store_true", help="download every alias (production, challenger) and write aliases.json next to them")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")   # shows the service's own messages
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    settings = load_settings()
    if args.export_bundle:
        return export_bundle(settings)
    if args.export:
        from src.serving.app import Service
        app = create_app(settings)
        model = app.state.service.get(args.export)
        print(f"{model.name} v{model.version} ({model.arch}) is in the cache: {settings['registry']['cache_dir']}")
        return 0
    import uvicorn
    uvicorn.run(create_app(settings), host=args.host or settings["server"]["host"], port=args.port or settings["server"]["port"],
                log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
