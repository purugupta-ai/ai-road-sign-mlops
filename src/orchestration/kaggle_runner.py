"""Run the training on Kaggle from the laptop, without opening a browser.

Steps (each is a function, so the Prefect flow can retry or skip them):
  package_code / package_data   zip what the GPU session needs and compute a checksum of it
  ensure_dataset                upload to Kaggle only when the checksum changed since the last upload
  push_kernel                   write the job list into the kernel script and start it on a GPU
  wait_for_kernel               poll until it finishes (or the time limit is reached)
  download_outputs              fetch the outputs and point the MLflow store at the local folder
  check_jobs                    refuse to import when a job failed

Credentials come from the environment (.env): KAGGLE_USERNAME and KAGGLE_API_TOKEN (or KAGGLE_KEY).
They are never written to a file by this code.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
import zipfile
from pathlib import Path

from src.validation.common import PROJECT_ROOT, resolve

CODE_ITEMS = ["src", "configs"]
CODE_SKIP_DIRS = {"__pycache__", ".pytest_cache"}
DATA_ITEMS = ["data/processed/yolo", "data/processed/crops", "data/processed/crops.csv",
              "data/processed/processed_images.csv", "data/splits/split_summary.json"]
OPTIONAL_CODE_FILES = ["yolo26s.pt", "pytest.ini"]          # included when present (the weights save a download inside the Kaggle session)


class KaggleError(RuntimeError):
    pass


# ----------------------------------------------------------------------- credentials
def load_env(root: Path = PROJECT_ROOT) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(root / ".env")
    except ImportError:
        pass


def credentials_problem() -> str | None:
    """None when credentials look usable, otherwise a plain-language reason."""
    if not os.environ.get("KAGGLE_USERNAME"):
        return "KAGGLE_USERNAME is missing in .env"
    if not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        return "KAGGLE_API_TOKEN (or KAGGLE_KEY) is missing in .env"
    return None


def get_api():
    problem = credentials_problem()
    if problem:
        raise KaggleError(problem)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


# ----------------------------------------------------------------------- packaging
def iter_files(root: Path, item: str):
    path = root / item
    if path.is_file():
        yield path
    elif path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file() and not (set(p.relative_to(root).parts) & CODE_SKIP_DIRS) and p.suffix != ".pyc":
                yield p


def checksum(root: Path, items: list[str]) -> str:
    """sha256 over the relative names and the bytes of every file, in a fixed order."""
    digest = hashlib.sha256()
    for item in items:
        for path in iter_files(root, item):
            digest.update(path.relative_to(root).as_posix().encode())
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
    return digest.hexdigest()


def make_zip(root: Path, items: list[str], target: Path) -> str:
    """Write a zip of the items (deterministic names and order) and return the checksum of the content."""
    missing = [i for i in items if not (root / i).exists()]
    if missing:
        raise KaggleError(f"cannot package, missing: {', '.join(missing)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            for path in iter_files(root, item):
                zf.write(path, path.relative_to(root).as_posix())
    tmp.replace(target)
    return checksum(root, items)


def package_code(work: Path, root: Path = PROJECT_ROOT) -> dict:
    items = CODE_ITEMS + [f for f in OPTIONAL_CODE_FILES if (root / f).is_file()]
    folder = work / "package_code"
    shutil.rmtree(folder, ignore_errors=True)
    sha = make_zip(root, items, folder / "code.zip")
    (folder / "CHECKSUM.txt").write_text(sha, encoding="utf-8")
    return {"folder": folder, "sha256": sha, "bytes": (folder / "code.zip").stat().st_size}


def package_data(work: Path, root: Path = PROJECT_ROOT) -> dict:
    folder = work / "package_data"
    shutil.rmtree(folder, ignore_errors=True)
    sha = make_zip(root, DATA_ITEMS, folder / "data.zip")
    (folder / "CHECKSUM.txt").write_text(sha, encoding="utf-8")
    return {"folder": folder, "sha256": sha, "bytes": (folder / "data.zip").stat().st_size}


# ----------------------------------------------------------------------- upload state
def read_state(work: Path) -> dict:
    try:
        return json.loads((work / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(work: Path, state: dict) -> None:
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(work / "state.json")


def dataset_exists(api, ref: str) -> bool:
    try:
        api.dataset_status(ref)
        return True
    except Exception:
        return False


def ensure_dataset(api, username: str, slug: str, title: str, package: dict, work: Path,
                   wait_minutes: float = 30, poll_seconds: float = 15, sleep=time.sleep) -> str:
    """Upload the package as a private dataset, only when its checksum differs from the last upload.

    Returns 'unchanged', 'created' or 'new version'."""
    state = read_state(work)
    key = f"dataset:{slug}"
    ref = f"{username}/{slug}"
    if state.get(key, {}).get("sha256") == package["sha256"] and dataset_exists(api, ref):
        return "unchanged"
    folder: Path = package["folder"]
    (folder / "dataset-metadata.json").write_text(json.dumps({
        "title": title, "id": ref, "licenses": [{"name": "other"}], "isPrivate": True}, indent=2), encoding="utf-8")
    if dataset_exists(api, ref):
        api.dataset_create_version(str(folder), version_notes=f"checksum {package['sha256'][:12]}", quiet=True, dir_mode="skip")
        outcome = "new version"
    else:
        api.dataset_create_new(str(folder), public=False, quiet=True, dir_mode="skip")
        outcome = "created"
    deadline = time.time() + wait_minutes * 60
    while True:                                           # a new version is usable only when Kaggle says it is ready
        try:
            if str(api.dataset_status(ref)).lower() == "ready":
                break
        except Exception:
            pass
        if time.time() > deadline:
            raise KaggleError(f"dataset {ref} was uploaded but is not ready after {wait_minutes} minutes")
        sleep(poll_seconds)
    state[key] = {"sha256": package["sha256"], "uploaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_state(work, state)
    return outcome


# ----------------------------------------------------------------------- jobs and kernel
def build_jobs(profile: dict, mcfg: dict) -> list[dict]:
    """The training jobs of a profile: for every seed, architecture 1, the architecture 2 detector and the classifier.

    A profile may set imgsz (detector image size; the run names then carry it) and detectors_only (no classifier job:
    a tuning run reuses the classifier of the base run, because crops do not depend on the detector's image size)."""
    from src.orchestration.pipeline import run_names
    jobs, imgsz = [], profile.get("imgsz")
    for seed in profile["seeds"]:
        names = run_names(seed, imgsz)
        for arch in (1, 2):
            job = {"kind": "detector", "arch": arch, "seed": seed, "name": names[f"arch{arch}"],
                   "epochs": profile.get("detector_epochs"), "fraction": profile.get("fraction", 1.0)}
            if imgsz:
                job["imgsz"] = int(imgsz)
            jobs.append(job)
        if not profile.get("detectors_only"):
            jobs.append({"kind": "classifier", "arch": 2, "seed": seed, "name": names["classifier"],
                         "epochs": profile.get("classifier_epochs")})
    return jobs


def write_kernel_folder(work: Path, username: str, kcfg: dict, jobs: list[dict], git: dict, template: Path | None = None) -> Path:
    template = template or Path(__file__).with_name("kaggle_kernel.py")
    folder = work / "kernel"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    payload = json.dumps({"jobs": jobs, "git": git})
    assert "'''" not in payload
    (folder / "run_kernel.py").write_text(template.read_text(encoding="utf-8").replace("__JOBS__", payload), encoding="utf-8")
    title = kcfg["kernel"].replace("-", " ")
    metadata = {"id": f"{username}/{kcfg['kernel']}", "title": title, "code_file": "run_kernel.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [f"{username}/{kcfg['code_dataset']}", f"{username}/{kcfg['data_dataset']}"],
                "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def push_kernel(api, folder: Path, accelerator: str = "") -> None:
    kwargs = {"acc": accelerator} if accelerator else {}
    response = api.kernels_push(str(folder), **kwargs)
    error = getattr(response, "error", None)
    if error:
        hint = ""
        if "session count" in str(error).lower():
            hint = (" Kaggle allows 2 GPU sessions at once and earlier ones are still queued or running. Open "
                    "https://www.kaggle.com/code, your notebook, 'View Active Events', and stop them, then run again.")
        raise KaggleError(f"Kaggle refused the kernel: {error}.{hint}")


def kernel_status(api, ref: str) -> tuple[str, str]:
    """('queued'|'running'|'complete'|'error'|'cancel...'|'unknown', message)"""
    response = api.kernels_status(ref)
    status = getattr(response, "status", response)
    name = str(getattr(status, "name", status)).lower().split(".")[-1]
    return name, str(getattr(response, "failure_message", "") or "")


def wait_for_kernel(api, ref: str, timeout_hours: float, poll_seconds: float = 60, sleep=time.sleep, log=print) -> str:
    deadline = time.time() + timeout_hours * 3600
    last = None
    while True:
        name, message = kernel_status(api, ref)
        if name != last:
            log(f"Kaggle kernel {ref}: {name}")
            last = name
        if name == "complete":
            return name
        if name.startswith("error") or name.startswith("cancel"):
            raise KaggleError(f"Kaggle kernel ended with status {name}. {message}".strip())
        if time.time() > deadline:
            raise KaggleError(f"Kaggle kernel did not finish within {timeout_hours} hours (last status: {name})")
        sleep(poll_seconds)


def download_outputs(api, ref: str, target: Path, page_size: int = 5, log=print) -> list[str]:
    """Download the kernel's output a few files at a time, so progress is visible and one slow file shows up by name.

    An empty page token asks for the first page and keeps the Kaggle client from looping over all pages itself."""
    target.mkdir(parents=True, exist_ok=True)
    files, token, page = [], "", 0
    while True:
        names, token = api.kernels_output(ref, str(target), force=True, quiet=True, page_token=token, page_size=page_size)
        page += 1
        files += list(names or [])
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e6
        log(f"Downloaded page {page}: {len(files)} files, {size:.0f} MB so far")
        if not token:
            return files


def relocate_store(db_path: Path, old_root: str, new_root: Path) -> int:
    """Rewrite the artifact locations in a downloaded MLflow store (they point into the Kaggle session)."""
    new_uri = new_root.resolve().as_uri()
    changed = 0
    con = sqlite3.connect(db_path)
    try:
        for table, column in (("runs", "artifact_uri"), ("experiments", "artifact_location")):
            for old in (f"file://{old_root}", old_root):
                cur = con.execute(f"UPDATE {table} SET {column} = ? || substr({column}, ?) WHERE {column} LIKE ?",
                                  (new_uri, len(old) + 1, old + "%"))
                changed += cur.rowcount
        con.commit()
    finally:
        con.close()
    return changed


def check_jobs(outputs: Path, expected: list[dict]) -> dict:
    """Read jobs_status.json and raise when a job is missing or failed."""
    path = outputs / "jobs_status.json"
    if not path.is_file():
        raise KaggleError(f"{path} not found: the Kaggle session did not get as far as training")
    status = json.loads(path.read_text(encoding="utf-8"))
    done = {j["name"]: j for j in status["jobs"]}
    problems = [f"{j['name']}: not run" for j in expected if j["name"] not in done]
    problems += [f"{n}: failed (see {n}.log in the outputs)" for n, j in done.items() if not j.get("ok")]
    if problems:
        raise KaggleError("training jobs did not all succeed: " + "; ".join(problems))
    return status
