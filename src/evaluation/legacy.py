"""Adapters that let OLDER models (trained before this project) be scored on the same images and with the same rules.

  --legacy-single   PATH           an older single YOLO model that predicts Reflective / Non-Reflective itself
  --legacy-stage1   PATH           an older YOLO sign detector      } together: an older two-stage pipeline
  --legacy-stage2   PATH           an older ConvNeXt crop classifier }
  --legacy-class-map "0=Reflective,1=Non-Reflective"   class ids of the old models (default: names are matched)
  --legacy-imgsz 640               image size the old detectors were trained at
  --legacy-image-size 224          crop size the old classifier was trained at

Inspect the old files first (nothing is scored):
    python -m src.evaluation.legacy --legacy-single PATH --legacy-stage1 PATH --legacy-stage2 PATH

Old checkpoints are Python pickles: only open files that you made yourself.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from src.evaluation.predictions import ModelSpec


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--legacy-single")
    p.add_argument("--legacy-stage1")
    p.add_argument("--legacy-stage2")
    p.add_argument("--legacy-class-map", help='for example "0=Reflective,1=Non-Reflective"')
    p.add_argument("--legacy-imgsz", type=int)
    p.add_argument("--legacy-image-size", type=int, default=224)


def parse_class_map(text: str | None) -> dict[int, str] | None:
    if not text:
        return None
    mapping = {}
    for part in text.split(","):
        key, _, name = part.partition("=")
        mapping[int(key.strip())] = name.strip()
    return mapping


def specs_from_args(args) -> list[ModelSpec]:
    options = {"class_map": parse_class_map(args.legacy_class_map), "imgsz": args.legacy_imgsz,
               "image_size": args.legacy_image_size}
    specs = []
    if args.legacy_single:
        specs.append(ModelSpec("legacy_single", "legacy_single", {"detector": args.legacy_single}, options))
    if args.legacy_stage1 or args.legacy_stage2:
        if not (args.legacy_stage1 and args.legacy_stage2):
            raise SystemExit("--legacy-stage1 and --legacy-stage2 go together")
        specs.append(ModelSpec("legacy_two_stage", "legacy_two_stage",
                               {"detector": args.legacy_stage1, "classifier": args.legacy_stage2}, options))
    return specs


def normalise(name: str) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower())


def class_mapping(model_names: dict, explicit: dict | None, class_names: dict[int, str]) -> dict[int, str]:
    """Old class id -> this project's class name."""
    if explicit:
        return {int(k): v for k, v in explicit.items()}
    wanted = {normalise(v): v for v in class_names.values()}
    mapping = {int(i): wanted.get(normalise(n)) for i, n in model_names.items()}
    if any(v is None for v in mapping.values()):
        raise ValueError(f"cannot match the old model's classes {dict(model_names)} to {list(class_names.values())}. "
                         f'Pass --legacy-class-map "0=Reflective,1=Non-Reflective" with the right ids.')
    return mapping


def timm_to_torchvision(state: dict) -> dict:
    """Rename the weights of a timm ConvNeXt (stem/stages/head) to torchvision's layout (features/classifier).

    The two libraries build the same network; only the names and the shape of the layer-scale parameter differ.
    Anything not recognised is left under its old name so that the strict load reports it."""
    import re
    out = {}
    for key, value in state.items():
        new = key
        if key.startswith("stem.0."):
            new = "features.0.0." + key[7:]
        elif key.startswith("stem.1."):
            new = "features.0.1." + key[7:]
        elif (m := re.fullmatch(r"stages\.(\d+)\.downsample\.(\d)\.(.+)", key)):
            new = f"features.{2 * int(m[1])}.{m[2]}.{m[3]}"
        elif (m := re.fullmatch(r"stages\.(\d+)\.blocks\.(\d+)\.(.+)", key)):
            stage, block, rest = int(m[1]), m[2], m[3]
            names = {"conv_dw.": "block.0.", "norm.": "block.2.", "mlp.fc1.": "block.3.", "mlp.fc2.": "block.5."}
            if rest == "gamma":
                new, value = f"features.{2 * stage + 1}.{block}.layer_scale", value.reshape(-1, 1, 1)
            else:
                for old, repl in names.items():
                    if rest.startswith(old):
                        new = f"features.{2 * stage + 1}.{block}.{repl}{rest[len(old):]}"
        elif key.startswith("head.norm."):
            new = "classifier.0." + key[10:]
        elif key.startswith("head.fc."):
            new = "classifier.2." + key[8:]
        out[new] = value
    return out


def checkpoint_classes(path: str) -> list[str] | None:
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    classes = obj.get("classes") if isinstance(obj, dict) else None
    return [str(c) for c in classes] if classes else None


def load_classifier(path: str, device: str = "cpu"):
    """An old ConvNeXt-Tiny: a whole pickled model, or a state dict (possibly wrapped, possibly saved from DataParallel)."""
    import torch
    import torchvision
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj.eval()
    state = obj
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if any(k.startswith("stages.") for k in state):                # a timm ConvNeXt: same network, different key names
        state = timm_to_torchvision(state)
    head = next((k for k in state if k.endswith("classifier.2.weight")), None)
    if head is None:
        raise ValueError(f"{path}: no ConvNeXt classifier head found; first keys: {list(state)[:5]}")
    model = torchvision.models.convnext_tiny(weights=None, num_classes=state[head].shape[0])
    model.load_state_dict(state, strict=True)
    return model.eval()


def predict(spec: ModelSpec, items: dict, class_names: dict[int, str], imgsz: int, min_conf: float, max_det: int, device: str, log=print):
    from PIL import Image
    from ultralytics import YOLO

    from src.evaluation.evaluate import progress
    options = spec.options
    detector = YOLO(spec.weights["detector"])
    imgsz = int(options.get("imgsz") or (getattr(detector, "overrides", None) or {}).get("imgsz") or imgsz)   # the size it was trained at
    if spec.kind == "legacy_single":
        mapping = class_mapping(detector.names, options.get("class_map"), class_names)
        out = {}
        for number, (image_id, item) in enumerate(items.items(), start=1):
            progress(number, len(items), log)
            result = detector.predict(str(item["path"]), imgsz=imgsz, conf=min_conf, device=device, verbose=False, max_det=max_det)[0]
            out[image_id] = [(tuple(b), float(c), mapping[int(k)]) for b, c, k in
                             zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]
        return out, 0

    from src.evaluation.evaluate import predict_arch2
    from src.models.classifier import eval_transform
    from src.models.two_stage import TwoStagePredictor, ultralytics_detect_fn
    classifier = load_classifier(spec.weights["classifier"], device)
    out_features = next(m for m in reversed(list(classifier.modules())) if hasattr(m, "out_features")).out_features
    own = checkpoint_classes(spec.weights["classifier"])                      # the order the old classifier was trained with
    if own and len(own) == out_features:
        own = {i: name for i, name in enumerate(own)}
        mapping = class_mapping({i: n for i, n in own.items()}, options.get("class_map"), class_names)
    else:
        mapping = {int(k): v for k, v in (options.get("class_map") or {}).items()} or {i: class_names[i] for i in range(out_features)}
    predictor = TwoStagePredictor(ultralytics_detect_fn(detector, imgsz, min_conf, device, max_det), classifier,
                                  eval_transform(int(options.get("image_size", 224))), mapping, 0.10, 24,
                                  "cuda" if device != "cpu" else "cpu")
    return predict_arch2(predictor, items, log)


def inspect(args) -> int:
    """Print what the old files contain, so the right options can be chosen. Scores nothing."""
    from ultralytics import YOLO
    for label, path in (("single-stage YOLO", args.legacy_single), ("stage 1 detector", args.legacy_stage1)):
        if path:
            model = YOLO(path)
            train = getattr(model, "overrides", {}) or {}
            print(f"[{label}] {path}\n  classes: {dict(model.names)}\n  task: {model.task}  imgsz: {train.get('imgsz')}")
    if args.legacy_stage2:
        import torch
        obj = torch.load(args.legacy_stage2, map_location="cpu", weights_only=False)
        print(f"[stage 2 classifier] {args.legacy_stage2}\n  python type: {type(obj).__name__}")
        if isinstance(obj, dict):
            print(f"  top-level keys: {list(obj)[:12]}")
            for key in obj:
                if not isinstance(obj[key], (dict, torch.Tensor)) and not hasattr(obj[key], "state_dict"):
                    print(f"  {key}: {obj[key]!r}"[:200])
        try:
            model = load_classifier(args.legacy_stage2)
            head = next(m for m in reversed(list(model.modules())) if hasattr(m, "out_features"))
            print(f"  loads as ConvNeXt-Tiny with {head.out_features} output classes")
        except Exception as error:                                         # noqa: BLE001 - printed for the person
            print(f"  could NOT be loaded as a ConvNeXt-Tiny: {error}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect old model files")
    add_arguments(parser)
    sys.exit(inspect(parser.parse_args()))
