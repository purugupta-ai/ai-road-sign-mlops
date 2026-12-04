import csv
import json

import pytest

torch = pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")
yaml = pytest.importorskip("yaml")
from mlflow.tracking import MlflowClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.tracking.mlflow_utils import clean_metric_name, flatten, import_runs  # noqa: E402
from src.training import train_classifier  # noqa: E402


def test_metric_names_are_cleaned_and_nested_numbers_flattened():
    assert clean_metric_name("val (50%)#x") == "val _50___x"
    flat = flatten("", {"a": {"b": 1, "c": "text", "d": True}, "e": 2.5}, {})
    assert flat == {"a.b": 1.0, "e": 2.5}


def make_store(tmp_path, name):
    uri = "sqlite:///" + (tmp_path / f"{name}.db").as_posix()
    mlflow.set_tracking_uri(uri)
    return uri


def test_import_runs_copies_history_params_and_artifacts_and_is_repeatable(tmp_path):
    src = make_store(tmp_path, "src")
    exp = mlflow.create_experiment("exp", artifact_location=(tmp_path / "src_art").as_uri())
    artifact = tmp_path / "weights.txt"
    artifact.write_text("w", encoding="utf-8")
    with mlflow.start_run(experiment_id=exp, run_name="r1"):
        mlflow.set_tag("kind", "test")
        mlflow.log_param("seed", 1)
        for step in range(3):
            mlflow.log_metric("val.acc", 0.5 + step / 10, step=step)
        mlflow.log_artifact(str(artifact), "weights")
    try:                                                 # an unfinished run must not be imported
        run = mlflow.start_run(experiment_id=exp, run_name="r2")
        mlflow.end_run("FAILED")
    finally:
        mlflow.end_run()
    dst = make_store(tmp_path, "dst")
    first = import_runs(src, dst, tmp_path / "tmp")
    assert first == {"imported": 1, "skipped": 1}
    assert import_runs(src, dst, tmp_path / "tmp") == {"imported": 0, "skipped": 2}      # nothing is copied twice
    client = MlflowClient(dst)
    runs = client.search_runs([client.get_experiment_by_name("exp").experiment_id])
    assert len(runs) == 1 and runs[0].data.params["seed"] == "1" and runs[0].data.tags["kind"] == "test"
    assert [m.value for m in client.get_metric_history(runs[0].info.run_id, "val.acc")] == pytest.approx([0.5, 0.6, 0.7])
    assert any(a.path == "weights" for a in client.list_artifacts(runs[0].info.run_id))


def test_classifier_trains_for_two_epochs_on_tiny_crops_and_logs_to_mlflow(tmp_path):
    crops = tmp_path / "processed"
    rows = []
    for split, n in (("train", 8), ("val", 4)):
        for label, colour in (("Reflective", (200, 30, 30)), ("Non-Reflective", (30, 30, 200))):
            (crops / "crops" / split / label).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                rel = f"{split}/{label}/{i}.png"
                Image.new("RGB", (40, 40), colour).save(crops / "crops" / rel)
                rows.append({"file": rel, "image_id": f"{split}{label}{i}", "obj_index": 0, "split": split,
                             "label": label, "class_id": 0 if label == "Reflective" else 1})
    with open(crops / "crops.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data_cfg = {"class_names": {0: "Reflective", 1: "Non-Reflective"}, "positive_class": "Non-Reflective",
                "processing": {"out_dir": str(crops)}, "split": {"out_dir": str(tmp_path / "splits")}}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    model_cfg = yaml.safe_load(open("configs/model_config.yaml", encoding="utf-8"))
    model_cfg["classifier"]["image_size"] = 64
    model_cfg["training"]["classifier"].update(epochs=2, batch=4, warmup_epochs=1)
    model_cfg["mlflow"]["store_dir"] = str(tmp_path / "mlflow")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(model_cfg), encoding="utf-8")

    code = train_classifier.run(train_classifier.parse_args([
        "--config", str(tmp_path / "data.yaml"), "--model-config", str(tmp_path / "model.yaml"),
        "--out-dir", str(tmp_path / "runs"), "--no-pretrained", "--device", "cpu", "--workers", "0", "--seed", "1"]))
    assert code == 0
    out = tmp_path / "runs" / "arch2_convnext_tiny_seed1"
    assert (out / "best.pt").is_file()
    info = json.loads((out / "classifier.json").read_text(encoding="utf-8"))
    assert info["best_epoch"] in (0, 1) and info["val_report"]["balanced_accuracy"] is not None
    client = MlflowClient("sqlite:///" + (tmp_path / "mlflow" / "mlflow.db").as_posix())
    run = client.search_runs([client.get_experiment_by_name("arch2_convnext_tiny").experiment_id])[0]
    assert len(client.get_metric_history(run.info.run_id, "val.balanced_accuracy")) == 2
    assert run.data.tags["architecture"] == "2" and "resource.train_seconds" in run.data.metrics
