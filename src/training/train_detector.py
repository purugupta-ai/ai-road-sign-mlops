"""Train a YOLO26s detector and log the run to MLflow.

  --arch 1   Architecture 1: finds signs AND says Reflective / Non-Reflective (2 classes)
  --arch 2   Architecture 2, stage 1: finds signs only (1 class "sign")

Reads : data/processed/yolo (arch 1) or data/processed_signs (arch 2), configs/model_config.yaml
Writes: <out-dir>/<run name>/ (Ultralytics run), MLflow run with parameters, per-epoch metrics,
        resource use and the best weights.

    python -m src.training.train_detector --arch 1 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import mlflow
import yaml

from src.tracking.mlflow_utils import clean_metric_name, configure, default_uri, load_settings
from src.training.common import ResourceMeter, code_version, data_fingerprints, pick_device, seed_everything
from src.validation.common import load_config, resolve

ARCH = {1: {"data": ("processing", "yolo"), "experiment": "architecture_1", "nc": 2, "label": "arch1_yolo26s_2class"},
        2: {"data": ("signs_dataset", None), "experiment": "architecture_2_detector", "nc": 1, "label": "arch2_yolo26s_1class"}}


def data_yaml_for(cfg: dict, arch: int) -> Path:
    block, sub = ARCH[arch]["data"]
    root = resolve(cfg[block]["out_dir"])
    return (root / sub if sub else root) / "data.yaml"


def read_results(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(fh)]


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mcfg = yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    spec = ARCH[args.arch]
    data_yaml = data_yaml_for(cfg, args.arch)
    if not data_yaml.is_file():
        print(f"ERROR: {data_yaml} not found. Run the earlier stages first.")
        return 1
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    if len(names) != spec["nc"]:
        print(f"ERROR: {data_yaml} has {len(names)} classes, architecture {args.arch} needs {spec['nc']}.")
        return 1

    train_args = dict(mcfg["detector"]["train"])
    train_args.update({k: v for k, v in (("epochs", args.epochs), ("batch", args.batch)) if v is not None})
    train_args.pop("seed", None)                       # the seed always comes from --seed, so every run records its own
    imgsz = args.imgsz or mcfg["detector"]["imgsz"]
    device = pick_device(args.device)
    run_name = args.run_name or f"{spec['label']}_seed{args.seed}"
    out_dir = Path(args.out_dir)
    settings = load_settings(args.model_config)
    experiment_id = configure(args.tracking_uri or default_uri(settings), settings["experiments"][spec["experiment"]])

    from ultralytics import YOLO, settings as yolo_settings
    yolo_settings.update({"sync": False})
    seed_everything(args.seed)
    meter = ResourceMeter()
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as active:
        mlflow.set_tags({"architecture": str(args.arch), "stage": "detector", "seed": str(args.seed),
                         **{k: str(v) for k, v in code_version().items()},
                         **{k: str(v) for k, v in data_fingerprints(cfg).items()}})
        mlflow.log_params({"weights": mcfg["detector"]["weights"], "imgsz": imgsz, "device": device, "seed": args.seed,
                           "classes": json.dumps(names), "fraction": args.fraction,
                           **{f"train.{k}": v for k, v in train_args.items()}})
        model = YOLO(mcfg["detector"]["weights"])
        model.train(data=str(data_yaml), imgsz=imgsz, device=device, seed=args.seed, project=str(out_dir), name=run_name,
                    exist_ok=True, plots=False, workers=args.workers, fraction=args.fraction, verbose=False, **train_args)
        save_dir = Path(model.trainer.save_dir)
        rows = read_results(save_dir / "results.csv")
        for row in rows:
            step = int(float(row["epoch"]))
            for key, value in row.items():
                if key != "epoch":
                    try:
                        mlflow.log_metric(clean_metric_name(key), float(value), step=step)
                    except ValueError:
                        pass
        usage = meter.snapshot()
        mlflow.log_metrics({f"resource.{k}": v for k, v in usage.items() if isinstance(v, (int, float))})
        mlflow.set_tags({f"resource.{k}": str(v) for k, v in usage.items() if isinstance(v, str)})
        for name in ("best.pt", "last.pt"):
            if (save_dir / "weights" / name).is_file() and name == "best.pt":
                mlflow.log_artifact(str(save_dir / "weights" / name), "weights")
        for name in ("results.csv", "args.yaml"):
            if (save_dir / name).is_file():
                mlflow.log_artifact(str(save_dir / name), "training")
        summary = {"run_id": active.info.run_id, "run_name": run_name, "architecture": args.arch, "seed": args.seed,
                   "save_dir": str(save_dir), "best_weights": str(save_dir / "weights" / "best.pt"),
                   "epochs_run": len(rows), "resources": usage}
        (save_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Run {run_name} finished: {len(rows)} epochs in {usage['train_seconds']}s on {usage.get('gpu_name', 'cpu')}")
    print(f"Best weights: {summary['best_weights']}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a YOLO26s detector (architecture 1 or the stage-1 detector of architecture 2)")
    p.add_argument("--arch", type=int, choices=[1, 2], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--fraction", type=float, default=1.0, help="share of the train images to use (tests only)")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    p.add_argument("--out-dir", default="runs/train")
    p.add_argument("--run-name")
    p.add_argument("--tracking-uri")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
