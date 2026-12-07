"""The reference: what the production model predicted on the validation images, kept at its operating confidence."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.monitoring import features
from src.validation.common import resolve, utc_now, write_text_atomic


class ReferenceError(RuntimeError):
    pass


def cache_file(card: dict, mcfg: dict) -> Path:
    ref = mcfg["reference"]
    return resolve(ref["predictions_dir"]) / f"{card['model_id']}__{ref['split']}.json"


def build(card: dict, version: int, mcfg: dict, cache_path: Path | None = None) -> pd.DataFrame:
    """Writes <out_dir>/reference.csv and reference_meta.json; returns the frame."""
    path = cache_path or cache_file(card, mcfg)
    if not path.is_file():
        raise ReferenceError(f"no saved validation predictions at {path}: run the comparison first (python -m src.orchestration.pipeline_run --stages compare)")
    cache = json.loads(path.read_text(encoding="utf-8"))
    conf = float(card["operating_confidence"])
    frame = features.frame_from_cache(cache, conf)
    out = resolve(mcfg["reference"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "reference.csv", index=False)
    write_text_atomic(out / "reference_meta.json", json.dumps({"model_id": card["model_id"], "version": version, "operating_confidence": conf,
                                                                "images": len(frame), "source": str(path), "built_utc": utc_now()}, indent=2))
    return frame


def load(mcfg: dict) -> tuple[pd.DataFrame, dict]:
    out = resolve(mcfg["reference"]["out_dir"])
    if not (out / "reference.csv").is_file():
        raise ReferenceError("no reference yet: run  python -m src.monitoring.run --build-reference")
    return pd.read_csv(out / "reference.csv"), json.loads((out / "reference_meta.json").read_text(encoding="utf-8"))
