"""The training pipeline as plain functions (no Prefect needed to test them).

flow.py wraps each function as a Prefect task, so the same code runs with or without the dashboard.
"""
from __future__ import annotations

import json
import shutil
import statistics
import time
from pathlib import Path

import yaml

from src.orchestration import kaggle_runner as kr
from src.validation.common import git_info, resolve, utc_now, write_text_atomic

REQUIRED_DATA = ["data/processed/yolo/data.yaml", "data/processed/crops.csv", "data/splits/split_summary.json",
                 "data/splits/split_assignments.csv"]


def load_model_config(path: str = "configs/model_config.yaml") -> dict:
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


def new_tag(profile_name: str) -> str:
    return f"{profile_name}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"


def preflight(need_kaggle: bool) -> list[str]:
    """Plain-language problems that would stop the pipeline; empty when it can start."""
    problems = [f"{p} not found: run `dvc repro` first" for p in REQUIRED_DATA if not resolve(p).is_file()]
    if need_kaggle:
        kr.load_env()
        reason = kr.credentials_problem()
        if reason:
            problems.append(reason)
    return problems


def upload_and_train(api, username: str, mcfg: dict, jobs: list[dict], work: Path, outputs: Path,
                     sleep=time.sleep, log=print) -> dict:
    """Package, upload what changed, run the kernel on a GPU, download the outputs. Returns a small summary."""
    kcfg = mcfg["orchestration"]["kaggle"]
    code, data = kr.package_code(work), kr.package_data(work)
    log(f"Code package {code['bytes'] / 1e6:.1f} MB, data package {data['bytes'] / 1e6:.0f} MB")
    wait = float(kcfg["upload_wait_minutes"])
    code_result = kr.ensure_dataset(api, username, kcfg["code_dataset"], "road sign code", code, work, wait, sleep=sleep)
    data_result = kr.ensure_dataset(api, username, kcfg["data_dataset"], "road sign data", data, work, wait, sleep=sleep)
    log(f"Kaggle datasets: code {code_result}, data {data_result}")
    git = {k: str(v) for k, v in git_info().items() if k in ("git_commit", "git_dirty")}
    folder = kr.write_kernel_folder(work, username, kcfg, jobs, git)
    ref = f"{username}/{kcfg['kernel']}"
    try:
        active, _ = kr.kernel_status(api, ref)
    except Exception:                                          # the kernel does not exist yet on the first run
        active = "unknown"
    if active in ("queued", "running"):
        raise kr.KaggleError(f"{ref} is still {active} on Kaggle from an earlier run. Wait for it, then run with --resume to "
                             f"fetch its results, or stop it on Kaggle (notebook page, 'View Active Events') and run again.")
    kr.push_kernel(api, folder, kcfg.get("accelerator", ""))
    log(f"Kernel {ref} started with {len(jobs)} jobs")
    kr.wait_for_kernel(api, ref, float(kcfg["timeout_hours"]), float(kcfg["poll_seconds"]), sleep=sleep, log=log)
    files = kr.download_outputs(api, ref, outputs, log=log)
    return {"kernel": ref, "downloaded_files": len(files), "code": code_result, "data": data_result}


def download_finished_kernel(api, username: str, mcfg: dict, outputs: Path, log=print) -> dict:
    """Resume after an interrupted download: take the outputs of the kernel run that already finished, train nothing."""
    ref = f"{username}/{mcfg['orchestration']['kaggle']['kernel']}"
    name, message = kr.kernel_status(api, ref)
    if name != "complete":
        raise kr.KaggleError(f"cannot resume: kernel {ref} has status {name} {message}".strip())
    files = kr.download_outputs(api, ref, outputs, log=log)
    return {"kernel": ref, "downloaded_files": len(files), "resumed": True}


def resolve_outputs(root: Path) -> Path:
    """Kaggle returns its whole working folder, so the job results sit one level down (outputs/outputs).

    Return the folder that holds jobs_status.json, wherever it is below root."""
    for candidate in (root, root / "outputs"):
        if (candidate / "jobs_status.json").is_file():
            return candidate
    found = sorted(root.rglob("jobs_status.json"), key=lambda p: len(p.parts)) if root.is_dir() else []
    return found[0].parent if found else root


def import_outputs(outputs: Path, jobs: list[dict], dst_uri: str, tmp_dir: Path) -> dict:
    """Check the jobs, point the downloaded MLflow store at this folder, copy its runs into the project store."""
    from src.tracking.mlflow_utils import import_runs
    outputs = resolve_outputs(outputs)
    kr.check_jobs(outputs, jobs)
    db = outputs / "mlflow.db"
    if not db.is_file():
        raise kr.KaggleError(f"{db} not found in the downloaded outputs")
    kr.relocate_store(db, "/kaggle/working/outputs", outputs)
    return import_runs("sqlite:///" + db.as_posix(), dst_uri, tmp_dir)


def run_info_path(run_dir: Path) -> Path:
    return run_dir / "run_info.json"


def write_run_info(run_dir: Path, info: dict) -> None:
    """What a tuning run changed (e.g. the detector image size) and where its classifier comes from."""
    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path(run_dir).write_text(json.dumps(info, indent=2), encoding="utf-8")


def read_run_info(run_dir: Path) -> dict:
    path = run_info_path(run_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_names(seed: int, imgsz: int | None = None) -> dict[str, str]:
    """Training run names: the detector names carry the image size when it is not the standard one."""
    tail = f"_imgsz{imgsz}" if imgsz else ""
    return {"arch1": f"arch1_yolo26s_2class{tail}_seed{seed}", "arch2": f"arch2_yolo26s_1class{tail}_seed{seed}",
            "classifier": f"arch2_convnext_tiny_seed{seed}"}


def find_run_dir(outputs: Path, run_name: str) -> Path:
    found = [p for p in (outputs / "runs").rglob(run_name) if p.is_dir()] if (outputs / "runs").is_dir() else []
    if not found:
        raise kr.KaggleError(f"no folder for run {run_name} under {outputs / 'runs'}")
    return found[0]


def evaluation_args(arch: int, seed: int, outputs: Path, tag: str) -> list[str]:
    """Arguments for src.evaluation.evaluate for one architecture and seed (validation split only)."""
    outputs = resolve_outputs(outputs)
    if arch == 1:
        detector = find_run_dir(outputs, f"arch1_yolo26s_2class_seed{seed}") / "weights" / "best.pt"
        extra = []
    else:
        detector = find_run_dir(outputs, f"arch2_yolo26s_1class_seed{seed}") / "weights" / "best.pt"
        classifier = find_run_dir(outputs, f"arch2_convnext_tiny_seed{seed}") / "best.pt"
        extra = ["--classifier", str(classifier)]
    for p in [detector] + ([Path(extra[1])] if extra else []):
        if not p.is_file():
            raise kr.KaggleError(f"weights not found: {p}")
    return ["--arch", str(arch), "--detector", str(detector), "--tag", f"{tag}_seed{seed}"] + extra


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return round(statistics.mean(values), 4), round(statistics.stdev(values), 4) if len(values) > 1 else 0.0


def summarise(tag: str, seeds: list[int], reports_dir: Path, baselines_json: Path | None) -> dict:
    """Average the validation reports of one pipeline run, per architecture."""
    out = {"tag": tag, "seeds": seeds, "architectures": {}}
    for arch in (1, 2):
        rows = []
        for seed in seeds:
            path = reports_dir / f"evaluation_arch{arch}_val_{tag}_seed{seed}.json"
            if path.is_file():
                m = json.loads(path.read_text(encoding="utf-8"))["metrics"]
                rows.append({"seed": seed, "recall": m["positive"]["recall"], "precision": m["positive"]["precision"],
                             "ap50": m["positive"]["ap50"], "found": m["class_agnostic"]["recall"],
                             "class_right_when_found": m["classification_of_found"]["accuracy"]})
        out["architectures"][str(arch)] = {
            "seeds_done": [r["seed"] for r in rows],
            **{k: dict(zip(("mean", "std"), mean_std([r[k] for r in rows]))) for k in
               ("recall", "precision", "ap50", "found", "class_right_when_found")}}
    if baselines_json and baselines_json.is_file():
        scores = json.loads(baselines_json.read_text(encoding="utf-8"))["scores"]
        out["baselines_val"] = {n: {"balanced_accuracy": s["val"]["balanced_accuracy"],
                                    "recall": s["val"]["positive"]["recall"], "precision": s["val"]["positive"]["precision"]}
                                for n, s in scores.items()}
    return out


def summary_markdown(summary: dict, positive: str) -> str:
    fmt = lambda d: "-" if d["mean"] is None else f"{d['mean']} ± {d['std']}"          # noqa: E731
    lines = [f"# Training run {summary['tag']}", "", f"- Generated (UTC): {utc_now()}",
             f"- Seeds: {summary['seeds']}  |  split: validation (the test split is not touched until Phase 8)", "",
             f"## {positive}, mean ± std over seeds", "",
             "| architecture | seeds | recall | precision | AP50 | signs found | class right when found |", "|---|---|---|---|---|---|---|"]
    names = {"1": "1: YOLO26s alone", "2": "2: YOLO26s + ConvNeXt-Tiny"}
    for key, a in summary["architectures"].items():
        lines.append(f"| {names[key]} | {len(a['seeds_done'])} | {fmt(a['recall'])} | {fmt(a['precision'])} | {fmt(a['ap50'])} | "
                     f"{fmt(a['found'])} | {fmt(a['class_right_when_found'])} |")
    if "baselines_val" in summary:
        lines += ["", "## Shortcut baselines on validation (for reference)", "", "| baseline | balanced accuracy | recall | precision |", "|---|---|---|---|"]
        lines += [f"| {n} | {b['balanced_accuracy']} | {b['recall']} | {b['precision']} |" for n, b in summary["baselines_val"].items()]
        lines += ["", "Baselines classify objects that are already boxed; the detectors also have to find the signs, so the "
                  "two are not directly comparable. The like-for-like comparison on a common set is Phase 8.", ""]
    return "\n".join(lines)


def copy_manual_outputs(source: Path, target: Path) -> None:
    """Colab or a manual Kaggle download: use that folder as the outputs of this run."""
    if source.resolve() != target.resolve():
        shutil.copytree(source, target, dirs_exist_ok=True)
