"""Smoke tests for both architectures on the REAL processed data (CPU, a few minutes).

What is checked, and what is NOT:
  * detector (2 classes) and detector (1 class "sign"): the COCO-pretrained YOLO26s loads, its head
    is rebuilt for our classes, a few epochs on a handful of real images run end to end, the loss
    goes down, and the trained model produces boxes. This proves data, labels and model are
    compatible. It says NOTHING about accuracy: that is Phase 7 and 8.
  * classifier: ConvNeXt-Tiny builds with a 2-class head, real crops go through the training and the
    evaluation transform, and the loss falls on a small balanced sample.
  * pipeline: the two-stage predictor cuts exactly the same crop windows as the training crops.

    python -m src.models.smoke_test --what all
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import yaml

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def check(report: dict, name: str, ok: bool, detail: str) -> None:
    report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}")


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------
def detector_smoke(report: dict, tag: str, data_yaml: Path, expected_nc: int, weights: str,
                   work_dir: Path, epochs: int, fraction: float, imgsz: int, batch: int) -> None:
    from ultralytics import YOLO, settings
    settings.update({"sync": False})                       # no uploads
    print(f"\n[{tag}] data: {data_yaml}")
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    check(report, f"{tag}: data.yaml classes", len(names) == expected_nc, f"{names}")

    model = YOLO(weights)
    check(report, f"{tag}: pretrained model loads", model.task == "detect",
          f"{weights}: task {model.task}, {sum(p.numel() for p in model.model.parameters()) / 1e6:.1f}M parameters")
    started = time.time()
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, fraction=fraction, device="cpu",
                workers=0, project=str(work_dir), name=tag, exist_ok=True, plots=False, val=False, amp=False,
                seed=42, deterministic=True, verbose=False, warmup_epochs=0)
    seconds = time.time() - started
    check(report, f"{tag}: head rebuilt for our classes", int(model.model.nc) == expected_nc, f"nc={model.model.nc}")

    save_dir = Path(model.trainer.save_dir)
    rows = read_rows(save_dir / "results.csv")
    keys = [k for k in rows[0] if k.strip().startswith("train/") and k.strip().endswith("loss")]
    total = lambda row: sum(float(row[k]) for k in keys)                            # noqa: E731
    window = 2 if len(rows) >= 4 else 1                      # compare averages: single epochs are noisy
    first = sum(total(r) for r in rows[:window]) / window
    last = sum(total(r) for r in rows[-window:]) / window
    check(report, f"{tag}: training loss goes down", last < first,
          f"{first:.3f} -> {last:.3f} over {len(rows)} epochs ({seconds:.0f}s on this CPU)")

    trained = YOLO(str(save_dir / "weights" / "last.pt"))
    image = next(iter(sorted((data_yaml.parent / "images" / "val").glob("*.jpg"))))
    result = trained.predict(str(image), imgsz=imgsz, conf=0.001, device="cpu", verbose=False)[0]
    check(report, f"{tag}: trained model gives boxes", result.boxes.xyxy.shape[1] == 4,
          f"{len(result.boxes)} boxes on {image.name} (accuracy is not judged here)")


# --------------------------------------------------------------------------
# Classifier and pipeline
# --------------------------------------------------------------------------
def classifier_smoke(report: dict, cfg: dict, mcfg: dict, pretrained: bool, steps: int) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset

    from src.models.classifier import CropDataset, build_convnext_tiny, class_weights, eval_transform, train_transform

    torch.manual_seed(42)
    random.seed(42)
    ccfg = mcfg["classifier"]
    crops_root = resolve(cfg["processing"]["out_dir"]) / "crops"
    class_ids = {v: int(k) for k, v in cfg["class_names"].items()}
    print("\n[classifier]")
    train_ds = CropDataset(resolve(cfg["processing"]["out_dir"]) / "crops.csv", crops_root, "train",
                           train_transform(ccfg["image_size"], ccfg["augment"]), class_ids)
    eval_ds = CropDataset(resolve(cfg["processing"]["out_dir"]) / "crops.csv", crops_root, "train",
                          eval_transform(ccfg["image_size"]), class_ids)
    weights = class_weights(train_ds.labels, len(class_ids))
    check(report, "classifier: crops found", len(train_ds) > 0, f"{len(train_ds)} train crops, class weights {weights.tolist()}")

    x, _ = train_ds[0]
    check(report, "classifier: training transform", tuple(x.shape) == (3, ccfg["image_size"], ccfg["image_size"]),
          f"tensor {tuple(x.shape)}")

    per_class = [[i for i, c in enumerate(train_ds.labels) if c == k][:8] for k in sorted(class_ids.values())]
    indices = [i for group in per_class for i in group]
    loader = DataLoader(Subset(eval_ds, indices), batch_size=8, shuffle=True, num_workers=0)
    model = build_convnext_tiny(len(class_ids), pretrained=pretrained)
    out = model(torch.zeros(2, 3, ccfg["image_size"], ccfg["image_size"]))
    check(report, "classifier: model output", tuple(out.shape) == (2, len(class_ids)),
          f"logits {tuple(out.shape)}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"pretrained={pretrained}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    model.train()
    losses, started = [], time.time()
    while len(losses) < steps:
        for images, targets in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
            if len(losses) >= steps:
                break
    head, tail = sum(losses[:3]) / 3, sum(losses[-3:]) / 3
    check(report, "classifier: loss goes down on a small balanced sample", tail < head,
          f"{head:.3f} -> {tail:.3f} over {len(losses)} steps ({time.time() - started:.0f}s)")
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(next(iter(loader))[0]), dim=1)
    check(report, "classifier: probabilities", bool(torch.allclose(probs.sum(1), torch.ones(len(probs)), atol=1e-4)),
          "each row sums to 1")
    report["_classifier"] = model


def pipeline_smoke(report: dict, cfg: dict, mcfg: dict, pretrained: bool) -> None:
    from PIL import Image

    from src.models.classifier import build_convnext_tiny, eval_transform
    from src.models.two_stage import TwoStagePredictor, crop_window

    print("\n[pipeline]")
    out_root = resolve(cfg["processing"]["out_dir"])
    crops = read_rows(out_root / "crops.csv")
    processed = {r["image_id"]: r for r in read_rows(out_root / "processed_images.csv")
                 if r["split"] == "val" and float(r["scale"]) == 1.0}
    chosen = sorted(processed)[:12]
    if not chosen:
        check(report, "pipeline: validation images at full size exist", False,
              "every validation image was scaled down, so crop windows cannot be compared")
        return
    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    margin = float(cfg["processing"]["crop_margin"])
    model = report.pop("_classifier", None) or build_convnext_tiny(len(class_names), pretrained=pretrained)

    compared = within = 0
    classified = 0
    for image_id in chosen:
        item = processed[image_id]
        image = Image.open(out_root / "yolo" / "images" / item["file"]).convert("RGB")
        label_lines = (out_root / "yolo" / "labels" / item["split"] / f"{image_id}.txt").read_text(encoding="utf-8").split("\n")
        boxes = []
        for line in label_lines:
            if line.strip():
                _, cx, cy, w, h = line.split()
                cx, cy, w, h = float(cx) * image.width, float(cy) * image.height, float(w) * image.width, float(h) * image.height
                boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 1.0))
        predictor = TwoStagePredictor(lambda im, b=boxes: b, model, eval_transform(mcfg["classifier"]["image_size"]),
                                      class_names, margin, int(cfg["processing"]["min_crop_side_px"]))
        detections = predictor.predict(image)
        classified += sum(1 for d in detections if d["label"] is not None)
        listed = {int(r["obj_index"]): r for r in crops if r["image_id"] == image_id}
        for d, line in zip(detections, [l for l in label_lines if l.strip()]):
            reference = next((r for r in listed.values()
                              if abs(int(r["x0"]) - d["window"][0]) <= 1 and abs(int(r["y0"]) - d["window"][1]) <= 1), None)
            compared += 1
            within += reference is not None and abs(int(reference["x1"]) - d["window"][2]) <= 1 \
                and abs(int(reference["y1"]) - d["window"][3]) <= 1
    check(report, "pipeline: crop windows equal the training crops (within 1 px)", compared > 0 and within >= compared - 1,
          f"{within} of {compared} windows on {len(chosen)} validation images")
    check(report, "pipeline: crops are classified", classified > 0, f"{classified} crops classified")


# --------------------------------------------------------------------------
def report_markdown(report: dict) -> str:
    out = ["# Model smoke test", "", f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (code changed since commit: {report.get('git_dirty')})",
           f"- Settings: {report['settings']}", f"- **Verdict: {report['verdict']}**", "",
           "These checks show that the data, the labels and both architectures fit together. They say "
           "nothing about accuracy: a few epochs on a few images prove nothing about quality.", "",
           "| check | result | detail |", "|---|---|---|"]
    out += [f"| {c['check']} | {'ok' if c['ok'] else 'FAIL'} | {c['detail']} |" for c in report["checks"]]
    out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mcfg = yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    reports_dir = resolve(cfg["paths"]["reports_dir"])
    work_dir = resolve("runs/smoke")
    report = {"generated_utc": utc_now(), **git_info(), "checks": [],
              "settings": {"what": args.what, "epochs": args.epochs, "fraction": args.fraction,
                           "imgsz": args.imgsz, "classifier_pretrained": not args.no_pretrained}}
    weights = mcfg["detector"]["weights"]
    want = lambda name: args.what in ("all", name)                                   # noqa: E731
    if want("detector"):
        detector_smoke(report, "arch1_detector_2class", resolve(cfg["processing"]["out_dir"]) / "yolo" / "data.yaml", 2,
                       weights, work_dir, args.epochs, args.fraction, args.imgsz, args.batch)
    if want("signs"):
        detector_smoke(report, "arch2_detector_1class", resolve(cfg["signs_dataset"]["out_dir"]) / "data.yaml", 1,
                       weights, work_dir, args.epochs, args.fraction, args.imgsz, args.batch)
    if want("classifier") or want("pipeline"):
        if want("classifier"):
            classifier_smoke(report, cfg, mcfg, not args.no_pretrained, args.classifier_steps)
        if want("pipeline"):
            pipeline_smoke(report, cfg, mcfg, not args.no_pretrained)
    report.pop("_classifier", None)
    report["verdict"] = "PASS" if report["checks"] and all(c["ok"] for c in report["checks"]) else "FAIL"
    write_text_atomic(reports_dir / "model_smoke_report.json", json.dumps(report, indent=2))
    write_text_atomic(reports_dir / "model_smoke_report.md", report_markdown(report))
    print(f"\nVERDICT: {report['verdict']}   Report: {reports_dir / 'model_smoke_report.md'}")
    return 0 if report["verdict"] == "PASS" else 1


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke-test both architectures on the real processed data")
    p.add_argument("--what", choices=["all", "detector", "signs", "classifier", "pipeline"], default="all")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--fraction", type=float, default=0.03, help="share of the train images used by the detector smoke run")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--classifier-steps", type=int, default=12)
    p.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet download (for offline tests)")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
