"""Run a model once on a split and keep its raw predictions on disk.

Everything in the final comparison (thresholds, size groups, source families, bootstrap intervals) is
computed from these saved predictions, so the models run once per split. That matters most for the
TEST split: it is scored once per set of weights. The ledger remembers which weights have seen it, and a
second scoring is refused unless it is forced on purpose.

Each model has an id, a kind and its weight files:
  arch1             one YOLO model with two classes
  arch2             YOLO one-class detector + ConvNeXt-Tiny crop classifier
  legacy_single     an older single YOLO model (class mapping given)
  legacy_two_stage  an older detector + older classifier (see legacy.py)
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from src.validation.common import resolve, utc_now, write_text_atomic

PREDICTIONS_DIR = "artifacts/predictions"
LEDGER = "artifacts/reports/test_scoring_ledger.json"


@dataclass
class ModelSpec:
    model_id: str
    kind: str
    weights: dict[str, str] = field(default_factory=dict)       # role -> path, e.g. {"detector": ..., "classifier": ...}
    options: dict = field(default_factory=dict)                   # kind-specific settings (class mapping, image size, ...)

    def shas(self) -> dict[str, str]:
        """Checksums of the weight files, plus one of the settings: saved predictions are valid only for the same both."""
        out = {role: sha256_file(Path(p)) for role, p in sorted(self.weights.items())}
        if self.options:
            out["options"] = hashlib.sha256(json.dumps(self.options, sort_keys=True).encode()).hexdigest()
        return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_path(model_id: str, split: str) -> Path:
    return resolve(PREDICTIONS_DIR) / f"{model_id}__{split}.json"


def read_ledger() -> list[dict]:
    path = resolve(LEDGER)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def record_in_ledger(spec: ModelSpec, shas: dict[str, str]) -> None:
    entries = read_ledger()
    entries.append({"model_id": spec.model_id, "weights_sha256": shas, "split": "test", "scored_utc": utc_now()})
    write_text_atomic(resolve(LEDGER), json.dumps(entries, indent=2))


def load_cache(spec: ModelSpec, split: str, shas: dict[str, str]) -> dict | None:
    path = cache_path(spec.model_id, split)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data.get("weights_sha256") == shas else None          # cached for other weights: not usable


def ensure_predictions(spec: ModelSpec, split: str, items: dict, predictor_factory, allow_test: bool = False,
                       force: bool = False, log=print) -> dict:
    """Cached predictions of the model on the split, computing them first when they do not exist yet.

    predictor_factory(spec) -> callable(items, log) -> ({image_id: [(box, score, label)]}, unclassified)."""
    shas = spec.shas()
    cached = load_cache(spec, split, shas)
    if cached is not None:
        log(f"{spec.model_id} on {split}: using saved predictions")
        return cached
    if split == "test":
        if not allow_test:
            raise PermissionError("the test split is scored only with --allow-test, once per set of weights")
        already = [e for e in read_ledger() if e["weights_sha256"] == shas]
        if already and not force:
            raise PermissionError(f"{spec.model_id} was already scored on the test split on {already[0]['scored_utc']} and its "
                                  f"saved predictions are missing. Restore {cache_path(spec.model_id, split)} or pass --force-rescore.")
    log(f"{spec.model_id} on {split}: predicting {len(items)} images")
    started = time.time()
    predictions, unclassified = predictor_factory(spec)(items, log)
    sizes = {}
    for image_id, item in items.items():
        with Image.open(item["path"]) as im:
            sizes[image_id] = list(im.size)
    data = {"model_id": spec.model_id, "kind": spec.kind, "split": split, "weights": spec.weights, "weights_sha256": shas,
            "created_utc": utc_now(), "seconds_per_image": round((time.time() - started) / max(len(items), 1), 4),
            "unclassified": unclassified,
            "images": {i: {"size": sizes[i], "pred": [[*map(float, box), float(score), label] for box, score, label in predictions[i]]}
                       for i in items}}
    write_text_atomic(cache_path(spec.model_id, split), json.dumps(data))
    if split == "test":
        record_in_ledger(spec, shas)
    return data


def predictions_of(cache: dict) -> dict:
    """image id -> [(box, score, label)] in the form the metrics code expects."""
    return {i: [(tuple(p[:4]), p[4], p[5]) for p in v["pred"]] for i, v in cache["images"].items()}
