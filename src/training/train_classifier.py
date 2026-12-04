"""Train the ConvNeXt-Tiny crop classifier (architecture 2, stage 2) and log the run to MLflow.

Each epoch is scored on the VALIDATION crops. The epoch with the best validation score
(model_config: training.classifier.selection_metric) is kept. The test crops are never touched here.

Reads : data/processed/crops.csv and the crop files, configs/model_config.yaml
Writes: <out-dir>/<run name>/best.pt (weights), classifier.json, MLflow run

    python -m src.training.train_classifier --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import mlflow
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import classification_report
from src.models.classifier import CropDataset, build_convnext_tiny, class_weights, eval_transform, train_transform
from src.tracking.mlflow_utils import configure, default_uri, load_settings
from src.training.common import ResourceMeter, code_version, data_fingerprints, seed_everything
from src.validation.common import load_config, resolve


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def predict_all(model: nn.Module, loader: DataLoader, device: str) -> tuple[list[int], list[int]]:
    model.eval()
    truth, predicted = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        predicted += logits.argmax(1).cpu().tolist()
        truth += targets.tolist()
    return truth, predicted


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mcfg = yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    ccfg, tcfg = mcfg["classifier"], dict(mcfg["training"]["classifier"])
    tcfg.update({k: v for k, v in (("epochs", args.epochs), ("batch", args.batch)) if v is not None})
    crops_dir = resolve(cfg["processing"]["out_dir"])
    if not (crops_dir / "crops.csv").is_file():
        print(f"ERROR: {crops_dir / 'crops.csv'} not found. Run the process stage first.")
        return 1

    class_ids = {v: int(k) for k, v in cfg["class_names"].items()}
    names = {v: k for k, v in class_ids.items()}
    labels, positive = [names[i] for i in sorted(names)], cfg["positive_class"]
    size = int(ccfg["image_size"])
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    train_ds = CropDataset(crops_dir / "crops.csv", crops_dir / "crops", "train", train_transform(size, ccfg["augment"]), class_ids)
    val_ds = CropDataset(crops_dir / "crops.csv", crops_dir / "crops", "val", eval_transform(size), class_ids)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch"]), shuffle=True, generator=generator,
                              num_workers=args.workers, drop_last=len(train_ds) > int(tcfg["batch"]))
    val_loader = DataLoader(val_ds, batch_size=int(tcfg["batch"]), shuffle=False, num_workers=args.workers)

    model = build_convnext_tiny(len(class_ids), pretrained=not args.no_pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_ds.labels, len(class_ids)).to(device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    epochs, steps_per_epoch = int(tcfg["epochs"]), max(len(train_loader), 1)
    total_steps, warmup = epochs * steps_per_epoch, int(tcfg["warmup_epochs"]) * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: cosine_with_warmup(s, total_steps, warmup))
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_name = args.run_name or f"arch2_convnext_tiny_seed{args.seed}"
    out = Path(args.out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    settings = load_settings(args.model_config)
    experiment_id = configure(args.tracking_uri or default_uri(settings), settings["experiments"]["architecture_2_classifier"])
    meter = ResourceMeter()
    best_score, best_epoch, best_report = -1.0, -1, None

    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as active:
        mlflow.set_tags({"architecture": "2", "stage": "classifier", "seed": str(args.seed),
                         **{k: str(v) for k, v in code_version().items()},
                         **{k: str(v) for k, v in data_fingerprints(cfg).items()}})
        mlflow.log_params({"arch": ccfg["arch"], "pretrained": not args.no_pretrained, "image_size": size, "device": device,
                           "seed": args.seed, "train_crops": len(train_ds), "val_crops": len(val_ds),
                           **{f"train.{k}": v for k, v in tcfg.items()}, **{f"augment.{k}": v for k, v in ccfg["augment"].items()}})
        for epoch in range(epochs):
            model.train()
            running = 0.0
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimiser.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                    loss = loss_fn(model(images), targets)
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                running += loss.item()
            truth, predicted = predict_all(model, val_loader, device)
            report = classification_report([names[t] for t in truth], [names[p] for p in predicted], labels, positive)
            pos = report["positive"]
            metrics = {"train.loss": running / steps_per_epoch, "val.accuracy": report["accuracy"],
                       "val.balanced_accuracy": report["balanced_accuracy"], "val.positive_recall": pos["recall"],
                       "val.positive_precision": pos["precision"], "val.positive_f1": pos["f1"],
                       "lr": schedule.get_last_lr()[0]}
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None}, step=epoch)
            score = report[tcfg["selection_metric"]] if tcfg["selection_metric"] in report else report["positive"].get(tcfg["selection_metric"])
            if score is not None and score > best_score:
                best_score, best_epoch, best_report = score, epoch, report
                torch.save(model.state_dict(), out / "best.pt")
            print(f"epoch {epoch + 1}/{epochs}  loss {metrics['train.loss']:.4f}  val balanced acc {report['balanced_accuracy']}  "
                  f"{positive} recall {pos['recall']} precision {pos['precision']}")

        (out / "classifier.json").write_text(json.dumps({
            "arch": ccfg["arch"], "image_size": size, "class_names": {str(k): v for k, v in sorted(names.items())},
            "best_epoch": best_epoch, "selection_metric": tcfg["selection_metric"], "best_score": best_score,
            "val_report": best_report}, indent=2), encoding="utf-8")
        usage = meter.snapshot()
        mlflow.log_metrics({"best.epoch": float(best_epoch), f"best.val.{tcfg['selection_metric']}": float(best_score),
                            **{f"resource.{k}": v for k, v in usage.items() if isinstance(v, (int, float))}})
        mlflow.set_tags({f"resource.{k}": str(v) for k, v in usage.items() if isinstance(v, str)})
        mlflow.log_artifact(str(out / "best.pt"), "weights")
        mlflow.log_artifact(str(out / "classifier.json"), "weights")
        (out / "run_summary.json").write_text(json.dumps({
            "run_id": active.info.run_id, "run_name": run_name, "seed": args.seed, "best_epoch": best_epoch,
            "best_weights": str(out / "best.pt"), "resources": usage}, indent=2), encoding="utf-8")
    print(f"Run {run_name} finished in {usage['train_seconds']}s; best epoch {best_epoch + 1} ({tcfg['selection_metric']} {best_score})")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the ConvNeXt-Tiny crop classifier")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--out-dir", default="runs/train")
    p.add_argument("--run-name")
    p.add_argument("--tracking-uri")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
