"""Script that runs INSIDE Kaggle (a GPU session). Not imported by the rest of the project.

The runner copies this file, replaces the job list below, and pushes it as a Kaggle script. It
  1. finds the code and data datasets under /kaggle/input and unpacks them,
  2. installs the pinned Ultralytics and MLflow versions (Kaggle already has torch),
  3. builds the one-class dataset for architecture 2,
  4. runs every job (detector or classifier training, one MLflow run each) into /kaggle/working/outputs,
  5. writes outputs/jobs_status.json, which the laptop checks before it imports anything.
A failed job does not stop the others.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

JOBS = json.loads(r'''__JOBS__''')

INPUT = Path(os.environ.get("KERNEL_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KERNEL_WORKING", "/kaggle/working"))
PROJECT = WORK / "project"
OUT = WORK / "outputs"


def find(name: str) -> Path | None:
    for root, dirs, files in os.walk(INPUT):
        if name in files or name in dirs:
            return Path(root) / name
    return None


def unpack(archive: str, folders: list[str], target: Path) -> None:
    """The dataset arrives either as the zip we uploaded or already extracted by Kaggle."""
    zipped = find(archive)
    if zipped is not None and zipped.is_file():
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(target)
        return
    for folder in folders:
        extracted = find(folder)
        if extracted is None or not extracted.is_dir():
            raise SystemExit(f"neither {archive} nor folder {folder} found under {INPUT}")
        shutil.copytree(extracted, target / extracted.name, dirs_exist_ok=True)


def unpack_data(target: Path) -> None:
    """Put the processed data at target/data, whichever way Kaggle presented the dataset.

    Kaggle may keep our data.zip, or unpack it into a folder named after it (giving data/data/processed), or
    flatten it. The one thing that is always true: processed/yolo/data.yaml sits two folders below the data root."""
    zipped = find("data.zip")
    if zipped is not None and zipped.is_file():
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(target)
    else:
        marker = next((p for p in INPUT.rglob("data.yaml") if p.parent.name == "yolo" and p.parent.parent.name == "processed"), None)
        if marker is None:
            raise SystemExit(f"processed data not found under {INPUT}: no processed/yolo/data.yaml")
        shutil.copytree(marker.parents[2], target / "data", dirs_exist_ok=True)
    needed = target / "data" / "processed" / "yolo" / "data.yaml"
    if not needed.is_file():
        raise SystemExit(f"data unpacked but {needed} is missing")


def run(command: list[str], log: Path, env: dict) -> int:
    with open(log, "w", encoding="utf-8") as fh:
        return subprocess.run(command, cwd=OUT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    PROJECT.mkdir(parents=True, exist_ok=True)
    unpack("code.zip", ["src", "configs"], PROJECT)
    unpack_data(PROJECT)
    if not os.environ.get("KERNEL_SKIP_PIP"):                       # KERNEL_* switches exist so the laptop tests can run this script
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.226", "mlflow==3.18.0"], check=True)
    for weights in PROJECT.glob("*.pt"):                            # the jobs run in OUT, so give them the YOLO weights there
        shutil.copy2(weights, OUT)
    cpu = os.environ.get("KERNEL_DEVICE") == "cpu"
    env = {**os.environ, "PYTHONPATH": str(PROJECT), "MLFLOW_DISABLE_AGENT_HINT": "1",
           "PIPELINE_GIT_COMMIT": str(JOBS["git"].get("git_commit")), "PIPELINE_GIT_DIRTY": str(JOBS["git"].get("git_dirty"))}
    status = {"started": time.time(), "jobs": []}
    store = "sqlite:///" + (OUT / "mlflow.db").as_posix()

    built = subprocess.run([sys.executable, "-m", "src.models.signs_dataset"], cwd=PROJECT, env=env,
                           capture_output=True, text=True)
    (OUT / "signs_dataset.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    status["signs_dataset_ok"] = built.returncode == 0

    for job in JOBS["jobs"]:
        name = job["name"]
        if job["kind"] == "detector":
            command = [sys.executable, "-m", "src.training.train_detector", "--arch", str(job["arch"]), "--seed", str(job["seed"]),
                       "--device", "cpu" if cpu else "0", "--out-dir", str(OUT / "runs"), "--run-name", name, "--tracking-uri", store,
                       "--fraction", str(job["fraction"])]
            if job.get("imgsz"):
                command += ["--imgsz", str(job["imgsz"])]
            if not status["signs_dataset_ok"] and job["arch"] == 2:
                status["jobs"].append({**job, "ok": False, "seconds": 0, "note": "one-class dataset could not be built"})
                continue
        else:
            command = [sys.executable, "-m", "src.training.train_classifier", "--seed", str(job["seed"]), "--device", "cpu" if cpu else "cuda",
                       "--out-dir", str(OUT / "runs"), "--run-name", name, "--tracking-uri", store]
        if job.get("epochs"):
            command += ["--epochs", str(job["epochs"])]
        if job["kind"] == "classifier" and os.environ.get("KERNEL_NO_PRETRAINED"):
            command.append("--no-pretrained")
        if cpu:
            command += ["--workers", "0"]
        started = time.time()
        code = run(command, OUT / f"{name}.log", env)
        status["jobs"].append({**job, "ok": code == 0, "returncode": code, "seconds": round(time.time() - started, 1)})
        (OUT / "jobs_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    shutil.rmtree(PROJECT, ignore_errors=True)       # the unpacked data (thousands of files) must not end up in the downloaded output
    status["finished"] = time.time()
    (OUT / "jobs_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
