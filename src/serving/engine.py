"""Load a model version from the registry and turn it into one predict() function for both architectures.

predict(image, conf) returns boxes in the coordinates of the image it was given:
  {"box": [x0, y0, x1, y1], "label": "Non-Reflective", "score": 0.83, "class_id": 1}
Architecture 1 scores a box with the detector confidence; architecture 2 with detector confidence times the
classifier probability (the same rule as in the evaluation). Boxes under the operating confidence are dropped.
Architecture 2 boxes too small to classify are counted, never guessed.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from src.registry.hashing import file_sha256


class ModelUnavailable(RuntimeError):
    """The registry has no such version, or its files are damaged."""


@dataclass
class LoadedModel:
    arch: str
    name: str
    version: int
    alias: str
    card: dict
    predict_fn: object
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def operating_confidence(self) -> float:
        return float(self.card["operating_confidence"])

    def info(self) -> dict:
        return {"architecture": self.arch, "registered_model": self.name, "version": self.version, "alias": self.alias,
                "operating_confidence": self.operating_confidence, "detector_imgsz": self.card.get("detector_imgsz"), "training_run": self.card.get("training_run"),
                "model_id": self.card.get("model_id"), "positive_class": self.card.get("positive_class"),
                "class_names": self.card.get("class_names"), "validation": self.card.get("validation"),
                "test": self.card.get("test"), "dataset": self.card.get("dataset"), "caveats": self.card.get("caveats", []),
                "registered_utc": self.card.get("registered_utc")}

    def predict(self, image: Image.Image, conf: float | None = None) -> dict:
        with self.lock:                                               # one picture at a time: the model objects are not thread-safe
            return self.predict_fn(image, self.operating_confidence if conf is None else conf)


def verify_files(folder: Path, card: dict) -> None:
    for name, meta in card.get("files", {}).items():
        path = folder / name
        if not path.is_file():
            raise ModelUnavailable(f"model file missing: {path}")
        if file_sha256(path) != meta["sha256"]:
            raise ModelUnavailable(f"model file {name} does not match the checksum in its model card (damaged or replaced)")


def arch1_predict_fn(model, card: dict, device: str):
    imgsz, max_det = int(card["detector_imgsz"]), int(card.get("max_detections", 50))
    names = {int(k): v for k, v in card["class_names"].items()}

    def predict(image: Image.Image, conf: float) -> dict:
        result = model.predict(image, imgsz=imgsz, conf=max(conf, 0.001), device=device,
                               verbose=False, max_det=max_det)[0]
        detections = [{"box": [float(v) for v in b], "label": names[int(k)], "score": float(c), "class_id": int(k)}
                      for b, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]
        return {"detections": detections, "unclassified_small": 0}
    return predict


def arch2_predict_fn(predictor, conf_floor: float):
    def predict(image: Image.Image, conf: float) -> dict:
        kept, small = [], 0
        for d in predictor.predict(image):
            if d["label"] is None:
                small += 1
                continue
            score = d["det_conf"] * d["probabilities"][d["class_id"]]
            if score >= conf:
                kept.append({"box": [float(v) for v in d["box"]], "label": d["label"], "score": float(score), "class_id": int(d["class_id"])})
        return {"detections": sorted(kept, key=lambda x: -x["score"]), "unclassified_small": small}
    return predict


def build_predict_fn(arch: str, folder: Path, card: dict, device: str, processing: dict):
    from ultralytics import YOLO
    if arch == "arch1":
        return arch1_predict_fn(YOLO(str(folder / "detector.pt")), card, device)
    import torch

    from src.models.classifier import build_convnext_tiny, eval_transform
    from src.models.two_stage import TwoStagePredictor, ultralytics_detect_fn
    names = {int(k): v for k, v in card["class_names"].items()}
    classifier = build_convnext_tiny(len(names), pretrained=False)
    classifier.load_state_dict(torch.load(folder / "classifier.pt", map_location="cpu"))
    meta = card.get("classifier", {})
    min_conf = float(card["min_confidence"])
    detect = ultralytics_detect_fn(YOLO(str(folder / "detector.pt")), int(card["detector_imgsz"]), min_conf, device,
                                   int(card.get("max_detections", 50)))
    predictor = TwoStagePredictor(detect, classifier, eval_transform(int(meta.get("image_size", 224))), names,
                                  float(meta.get("crop_margin", processing["crop_margin"])),
                                  int(meta.get("min_crop_side_px", processing["min_crop_side_px"])), device)
    return arch2_predict_fn(predictor, min_conf)


def cached_folder(cache_dir: Path, name: str, version: int) -> Path:
    return cache_dir / name / f"v{version}"


def fetch(client, name: str, alias: str, cache_dir: Path) -> tuple[int, Path, dict]:
    """Download (once) the version that holds the alias; returns (version, folder, model card)."""
    from mlflow.exceptions import MlflowException
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException as error:
        raise ModelUnavailable(f"the registered model '{name}' has no version with the alias '{alias}'") from error
    number = int(version.version)
    folder = cached_folder(cache_dir, name, number)
    if not (folder / "model_card.json").is_file():
        import shutil
        import tempfile

        import mlflow
        folder.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                downloaded = Path(mlflow.artifacts.download_artifacts(artifact_uri=version.source, dst_path=tmp))
                if folder.exists():
                    shutil.rmtree(folder)
                shutil.move(str(downloaded), str(folder))
        except Exception as error:                                           # noqa: BLE001
            raise ModelUnavailable(f"cannot download {name} v{number} from {version.source}: {error}") from error
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    verify_files(folder, card)
    return number, folder, card


def load_from_registry(client, arch: str, name: str, alias: str, cache_dir: Path, device: str, processing: dict) -> LoadedModel:
    number, folder, card = fetch(client, name, alias, cache_dir)
    return LoadedModel(arch, name, number, alias, card, build_predict_fn(arch, folder, card, device, processing))


# ---- bundle mode: the service reads a folder instead of asking an MLflow registry (used in Docker, where there is no registry)
ALIASES_FILE = "aliases.json"


def write_bundle_aliases(cache_dir: Path, entries: dict[str, dict]) -> Path:
    """entries: alias -> {"arch", "name", "version"}. The model folders are the ones fetch() already keeps in the cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / ALIASES_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_from_bundle(cache_dir: Path, alias: str, device: str, processing: dict) -> LoadedModel:
    path = cache_dir / ALIASES_FILE
    if not path.is_file():
        raise ModelUnavailable(f"no {ALIASES_FILE} in {cache_dir}: export the bundle first (python -m src.serving.run --export-bundle)")
    entry = json.loads(path.read_text(encoding="utf-8")).get(alias)
    if not entry:
        raise ModelUnavailable(f"the bundle has no model for the alias '{alias}'")
    folder = cached_folder(cache_dir, entry["name"], int(entry["version"]))
    if not (folder / "model_card.json").is_file():
        raise ModelUnavailable(f"the bundle lists {entry['name']} v{entry['version']} but its folder {folder} is missing")
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    verify_files(folder, card)
    return LoadedModel(entry["arch"], entry["name"], int(entry["version"]), alias, card, build_predict_fn(entry["arch"], folder, card, device, processing))
