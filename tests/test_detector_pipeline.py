"""Slow end-to-end check: train a detector for one epoch on tiny synthetic images, then evaluate it.

Needs the YOLO26s weights; skipped when they are not on disk (set YOLO_TEST_WEIGHTS to their path)."""
import csv
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("ultralytics")
from PIL import Image, ImageDraw  # noqa: E402

WEIGHTS = os.environ.get("YOLO_TEST_WEIGHTS", "yolo26s.pt")
pytestmark = pytest.mark.skipif(not Path(WEIGHTS).is_file(), reason="YOLO26s weights not available")


def build(tmp_path):
    root = tmp_path / "processed"
    names = ["Reflective", "Non-Reflective"]
    assignments = []
    for split, n in (("train", 8), ("val", 4)):
        (root / "yolo" / "images" / split).mkdir(parents=True)
        (root / "yolo" / "labels" / split).mkdir(parents=True)
        for i in range(n):
            image_id = f"{split}{i}"
            cls = i % 2
            im = Image.new("RGB", (128, 128), (90, 90, 90))
            ImageDraw.Draw(im).rectangle([32, 32, 96, 96], fill=(220, 30, 30) if cls == 0 else (30, 30, 220))
            im.save(root / "yolo" / "images" / split / f"{image_id}.jpg")
            (root / "yolo" / "labels" / split / f"{image_id}.txt").write_text(f"{cls} 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            assignments.append({"image_id": image_id, "source_family": "synthetic"})
    (root / "yolo" / "data.yaml").write_text(yaml.safe_dump({
        "path": (root / "yolo").as_posix(), "train": "images/train", "val": "images/val", "test": "images/val",
        "names": {0: names[0], 1: names[1]}}), encoding="utf-8")
    (tmp_path / "splits").mkdir()
    with open(tmp_path / "splits" / "split_assignments.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "source_family"])
        writer.writeheader()
        writer.writerows(assignments)
    data_cfg = {"class_names": {0: names[0], 1: names[1]}, "positive_class": names[1],
                "processing": {"out_dir": str(root), "crop_margin": 0.1, "min_crop_side_px": 8},
                "split": {"out_dir": str(tmp_path / "splits")}}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    mcfg = yaml.safe_load(open("configs/model_config.yaml", encoding="utf-8"))
    mcfg["detector"]["weights"] = WEIGHTS
    mcfg["detector"]["imgsz"] = 128
    mcfg["detector"]["train"].update(epochs=1, batch=4, patience=5)
    mcfg["mlflow"]["store_dir"] = str(tmp_path / "mlflow")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(mcfg), encoding="utf-8")
    return tmp_path


def test_architecture_1_trains_and_is_evaluated(tmp_path):
    from src.evaluation import evaluate
    from src.training import train_detector
    build(tmp_path)
    common = ["--config", str(tmp_path / "data.yaml"), "--model-config", str(tmp_path / "model.yaml")]
    assert train_detector.run(train_detector.parse_args(
        ["--arch", "1", "--device", "cpu", "--workers", "0", "--out-dir", str(tmp_path / "runs")] + common)) == 0
    summary = json.loads(next((tmp_path / "runs").rglob("run_summary.json")).read_text(encoding="utf-8"))
    assert Path(summary["best_weights"]).is_file() and summary["epochs_run"] == 1
    assert evaluate.run(evaluate.parse_args(
        ["--arch", "1", "--detector", summary["best_weights"], "--device", "cpu", "--out-dir", str(tmp_path / "eval")] + common)) == 0
    report = json.loads(next((tmp_path / "eval").glob("*.json")).read_text(encoding="utf-8"))
    assert report["images"] == 4 and report["split"] == "val"
    assert "synthetic" in report["by_family"]


def test_testing_on_the_test_split_needs_an_explicit_flag(tmp_path):
    from src.evaluation import evaluate
    build(tmp_path)
    code = evaluate.run(evaluate.parse_args(
        ["--arch", "1", "--detector", WEIGHTS, "--split", "test", "--device", "cpu",
         "--config", str(tmp_path / "data.yaml"), "--model-config", str(tmp_path / "model.yaml")]))
    assert code != 0


def test_architecture_2_detector_and_classifier_are_evaluated_together(tmp_path):
    import shutil
    from src.evaluation import evaluate
    from src.models.classifier import build_convnext_tiny
    from src.training import train_detector
    build(tmp_path)
    signs = tmp_path / "signs"                                   # the one-class copy of the dataset
    shutil.copytree(tmp_path / "processed" / "yolo", signs)
    for label_file in signs.rglob("*.txt"):
        label_file.write_text("0" + label_file.read_text(encoding="utf-8")[1:], encoding="utf-8")
    (signs / "data.yaml").write_text(yaml.safe_dump({
        "path": signs.as_posix(), "train": "images/train", "val": "images/val", "test": "images/val", "names": {0: "sign"}}),
        encoding="utf-8")
    cfg = yaml.safe_load((tmp_path / "data.yaml").read_text(encoding="utf-8"))
    cfg["signs_dataset"] = {"out_dir": str(signs), "class_name": "sign"}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    common = ["--config", str(tmp_path / "data.yaml"), "--model-config", str(tmp_path / "model.yaml")]
    assert train_detector.run(train_detector.parse_args(
        ["--arch", "2", "--device", "cpu", "--workers", "0", "--out-dir", str(tmp_path / "runs")] + common)) == 0
    summary = json.loads(next((tmp_path / "runs").rglob("run_summary.json")).read_text(encoding="utf-8"))
    classifier = tmp_path / "classifier" / "best.pt"
    classifier.parent.mkdir()
    torch.save(build_convnext_tiny(2, pretrained=False).state_dict(), classifier)
    (classifier.parent / "classifier.json").write_text(json.dumps({"image_size": 64}), encoding="utf-8")
    assert evaluate.run(evaluate.parse_args(
        ["--arch", "2", "--detector", summary["best_weights"], "--classifier", str(classifier), "--device", "cpu",
         "--out-dir", str(tmp_path / "eval")] + common)) == 0
    report = json.loads(next((tmp_path / "eval").glob("*.json")).read_text(encoding="utf-8"))
    assert report["architecture"] == 2 and report["images"] == 4
