"""Score a trained architecture on one split, end to end, with the same metrics for both.

  --arch 1  detector with 2 classes: box, class and confidence come from the one model
  --arch 2  detector with 1 class finds the signs, ConvNeXt classifies each crop; the score of
            a prediction is detector confidence x class probability. A sign that is too small
            to classify is counted as not predicted (a missed sign), and counted in the report.

Ground truth: the two-class labels of data/processed/yolo for the chosen split. Splits other
than the configured `evaluation.split` (val) need --allow-test, because the test split is meant to
be scored once, in the final comparison.

    python -m src.evaluation.evaluate --arch 1 --detector runs/train/arch1_yolo26s_2class_seed42/weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import mlflow
import yaml
from PIL import Image

from src.evaluation.metrics import evaluate_by_group, evaluate_detections
from src.tracking.mlflow_utils import configure, default_uri, flatten, load_settings
from src.training.common import code_version, data_fingerprints, pick_device
from src.validation.common import load_config, resolve, utc_now, write_text_atomic


def load_ground_truth(labels_dir: Path, images_dir: Path, class_names: dict[int, str]) -> dict:
    """image id -> {"path": image file, "gt": [(box in pixels, class name)]}."""
    items = {}
    for image in sorted(images_dir.glob("*.jpg")):
        with Image.open(image) as im:
            width, height = im.size
        gts = []
        for line in (labels_dir / f"{image.stem}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls, cx, cy, w, h = line.split()
                cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
                gts.append(((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), class_names[int(cls)]))
        items[image.stem] = {"path": image, "gt": gts}
    return items


def progress(number: int, total: int, log=print, every: int = 25) -> None:
    """Say how far along a long prediction loop is, so a slow laptop run is not mistaken for a hang."""
    if number == 1 or number % every == 0 or number == total:
        log(f"  predicted {number}/{total} images")


def predict_arch1(model, items: dict, imgsz: int, min_conf: float, device: str, class_names: dict[int, str],
                  max_det: int = 50, log=print) -> dict:
    out = {}
    for number, (image_id, item) in enumerate(items.items(), start=1):
        progress(number, len(items), log)
        result = model.predict(str(item["path"]), imgsz=imgsz, conf=min_conf, device=device, verbose=False, max_det=max_det)[0]
        out[image_id] = [(tuple(b), float(c), class_names[int(k)]) for b, c, k in
                         zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]
    return out


def predict_arch2(predictor, items: dict, log=print) -> tuple[dict, int]:
    out, unclassified = {}, 0
    for number, (image_id, item) in enumerate(items.items(), start=1):
        progress(number, len(items), log)
        with Image.open(item["path"]) as im:
            detections = predictor.predict(im.convert("RGB"))
        kept = []
        for d in detections:
            if d["label"] is None:
                unclassified += 1
                continue
            kept.append((d["box"], d["det_conf"] * d["probabilities"][d["class_id"]], d["label"]))
        out[image_id] = kept
    return out, unclassified


def report_markdown(report: dict) -> str:
    pos, positive = report["metrics"]["positive"], report["positive_class"]
    out = [f"# Evaluation: architecture {report['architecture']} on {report['split']}", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}`  |  weights: {report['weights']}",
           f"- Matching: IoU >= {report['metrics']['iou_threshold']}; precision and recall at confidence >= {report['metrics']['conf_threshold']}",
           f"- Images: {report['images']}  |  seconds per image: {report['seconds_per_image']}  |  unclassified small signs: {report['unclassified']}", "",
           f"## {positive} (positive class)", "",
           f"- Recall {pos['recall']} (95% interval {pos['recall_ci'][0]} to {pos['recall_ci'][1]}) on {pos['objects']} objects",
           f"- Precision {pos['precision']} (95% interval {pos['precision_ci'][0]} to {pos['precision_ci'][1]}) on {pos['predicted']} predictions",
           f"- AP50 {pos['ap50']}  |  mAP50 over both classes {report['metrics']['map50']}", "",
           "## Where do the errors come from?", ""]
    agn, cls = report["metrics"]["class_agnostic"], report["metrics"]["classification_of_found"]
    out += [f"- Signs found, whatever the class: recall {agn['recall']}, precision {agn['precision']}",
            f"- Of the signs found, the class was right {cls['accuracy']} of the time ({cls['correct']} of {cls['found']})", "",
            f"## {positive} per source family", "", "| family | objects | recall | precision |", "|---|---|---|---|"]
    out += [f"| {g} | {v['objects']} | {v['recall']} | {v['precision']} |" for g, v in report["by_family"].items()]
    out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mcfg = yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    ecfg = mcfg["evaluation"]
    split = args.split or ecfg["split"]
    if split != ecfg["split"] and not args.allow_test:
        print(f"ERROR: the {split} split is reserved for the final comparison. Use --allow-test only for that.")
        return 1
    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    labels, positive = [class_names[i] for i in sorted(class_names)], cfg["positive_class"]
    yolo = resolve(cfg["processing"]["out_dir"]) / "yolo"
    items = load_ground_truth(yolo / "labels" / split, yolo / "images" / split, class_names)
    device = pick_device(args.device)
    imgsz = args.imgsz or mcfg["detector"]["imgsz"]

    from ultralytics import YOLO
    detector = YOLO(args.detector)
    started = time.time()
    unclassified = 0
    if args.arch == 1:
        predictions = predict_arch1(detector, items, imgsz, float(ecfg["min_conf"]), device, class_names, int(ecfg.get("max_det", 50)))
    else:
        import torch
        from src.models.classifier import build_convnext_tiny, eval_transform
        from src.models.two_stage import TwoStagePredictor, ultralytics_detect_fn
        meta = json.loads(Path(args.classifier_meta or Path(args.classifier).with_name("classifier.json")).read_text(encoding="utf-8"))
        classifier = build_convnext_tiny(len(class_names), pretrained=False)
        classifier.load_state_dict(torch.load(args.classifier, map_location="cpu"))
        torch_device = "cuda" if device != "cpu" else "cpu"
        predictor = TwoStagePredictor(ultralytics_detect_fn(detector, imgsz, float(ecfg["min_conf"]), device, int(ecfg.get("max_det", 50))), classifier,
                                      eval_transform(int(meta["image_size"])), class_names,
                                      float(cfg["processing"]["crop_margin"]), int(cfg["processing"]["min_crop_side_px"]), torch_device)
        predictions, unclassified = predict_arch2(predictor, items)
    seconds = (time.time() - started) / max(len(items), 1)

    images = {i: {"gt": items[i]["gt"], "pred": predictions[i]} for i in items}
    metrics = evaluate_detections(images, labels, positive, float(ecfg["iou"]), float(ecfg["conf"]))
    with open(resolve(cfg["split"]["out_dir"]) / "split_assignments.csv", newline="", encoding="utf-8-sig") as fh:
        by_id = {r["image_id"]: r["source_family"] for r in csv.DictReader(fh)}
    family_of = {i: by_id.get(i, "unknown") for i in items}          # image files are named by image id
    by_family = evaluate_by_group(images, family_of, labels, positive, float(ecfg["iou"]), float(ecfg["conf"]))

    report = {"generated_utc": utc_now(), **code_version(), "architecture": args.arch, "split": split,
              "weights": args.detector + (f" + {args.classifier}" if args.arch == 2 else ""), "images": len(items),
              "seconds_per_image": round(seconds, 4), "unclassified": unclassified, "positive_class": positive,
              "metrics": metrics, "by_family": by_family}
    out_dir = Path(args.out_dir)
    name = f"evaluation_arch{args.arch}_{split}_{args.tag}".rstrip("_")
    write_text_atomic(out_dir / f"{name}.json", json.dumps(report, indent=2))
    write_text_atomic(out_dir / f"{name}.md", report_markdown(report))

    settings = load_settings(args.model_config)
    experiment_id = configure(args.tracking_uri or default_uri(settings), settings["experiments"]["evaluation"])
    with mlflow.start_run(experiment_id=experiment_id, run_name=name):
        mlflow.set_tags({"architecture": str(args.arch), "split": split, "parent_run": args.parent_run or "",
                         **{k: str(v) for k, v in code_version().items()}, **{k: str(v) for k, v in data_fingerprints(cfg).items()}})
        mlflow.log_params({"detector": args.detector, "iou": ecfg["iou"], "conf": ecfg["conf"]})
        mlflow.log_metrics(flatten("", {k: v for k, v in metrics.items() if k != "positive"}, {}))
        mlflow.log_metrics({"seconds_per_image": seconds, "unclassified": float(unclassified)})
        mlflow.log_artifact(str(out_dir / f"{name}.md"))
        mlflow.log_artifact(str(out_dir / f"{name}.json"))

    pos = metrics["positive"]
    print(f"=== Architecture {args.arch} on {split} ({len(items)} images) ===")
    print(f"{positive}: recall {pos['recall']} {pos['recall_ci']}  precision {pos['precision']} {pos['precision_ci']}  AP50 {pos['ap50']}")
    print(f"mAP50 {metrics['map50']}  |  signs found {metrics['class_agnostic']['recall']}  |  class right when found "
          f"{metrics['classification_of_found']['accuracy']}  |  unclassified small signs {unclassified}")
    print(f"Report: {out_dir / (name + '.md')}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate architecture 1 or 2 on a split")
    p.add_argument("--arch", type=int, choices=[1, 2], required=True)
    p.add_argument("--detector", required=True, help="detector weights (best.pt)")
    p.add_argument("--classifier", help="ConvNeXt weights (best.pt), architecture 2 only")
    p.add_argument("--classifier-meta")
    p.add_argument("--split")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="")
    p.add_argument("--parent-run")
    p.add_argument("--out-dir", default="artifacts/reports/evaluation")
    p.add_argument("--tracking-uri")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    args = p.parse_args(argv)
    if args.arch == 2 and not args.classifier:
        p.error("--classifier is required for architecture 2")
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
