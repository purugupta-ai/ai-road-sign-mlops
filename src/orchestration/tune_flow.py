"""Tuning experiment as a Prefect flow: retrain the two detectors at another image size and compare with the current models.

    python -m src.orchestration.tune_run --imgsz 960            # trains on Kaggle (about 100 GPU minutes), then compares on validation

Only the detectors are retrained (one seed): the ConvNeXt classifier works on crops, whose size does not depend on the
detector's image size, so the classifier of the base run is reused. The result is a validation comparison of the new
detectors against the standard ones, saved as artifacts/reports/comparison/phase8_comparison_<tune tag>_val_only.md.
If it wins, take it through the same gates as any model:
    python -m src.orchestration.pipeline_run --stages compare,register --tag <tune tag>          (register with --approve to replace production)
"""
from __future__ import annotations

import time
from pathlib import Path

from prefect import flow, get_run_logger

from src.evaluation import compare
from src.orchestration import reports
from src.orchestration import kaggle_runner as kr
from src.orchestration import pipeline as pl
from src.orchestration.compare_flow import newest_full_tag
from src.orchestration.flow import import_task, preflight_task, train_task
from src.validation.common import resolve


def tune_tag(imgsz: int) -> str:
    return f"tune{imgsz}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"


def problems_before_tuning(base_tag: str, seed: int) -> list[str]:
    mcfg = pl.load_model_config()
    work = resolve(mcfg["orchestration"]["work_dir"])
    if not base_tag or not (work / base_tag).is_dir():
        return [f"base run '{base_tag}' not found under {work}: run the full training first"]
    outputs = pl.resolve_outputs(work / base_tag / "outputs")
    try:
        pl.find_run_dir(outputs, pl.run_names(seed)["classifier"])
    except kr.KaggleError:
        return [f"no classifier for seed {seed} in the base run '{base_tag}'"]
    return []


@flow(name="road-sign-tune", log_prints=True)
def tune_flow(imgsz: int = 960, base_tag: str = "", seed: int = 42, outputs_dir: str = "", tag: str = "", resume: bool = False,
              bootstrap: int = 2000) -> str:
    """imgsz: detector image size to try. base_tag: the run to compare with (default: the newest full run).
    outputs_dir: finished outputs of the detector jobs (manual Colab run) instead of Kaggle."""
    mcfg = pl.load_model_config()
    work = resolve(mcfg["orchestration"]["work_dir"])
    base_tag = base_tag or newest_full_tag(work) or ""
    problems = problems_before_tuning(base_tag, seed)
    if problems:
        raise RuntimeError("Cannot start: " + "; ".join(problems))
    tag = tag or tune_tag(imgsz)
    get_run_logger().info(f"tuning run {tag}: detectors at {imgsz}px, compared with {base_tag}")
    jobs = kr.build_jobs({"seeds": [seed], "imgsz": imgsz, "detectors_only": True, "detector_epochs": None, "fraction": 1.0}, mcfg)
    outputs = work / tag / "outputs"
    pl.write_run_info(work / tag, {"imgsz": imgsz, "seeds": [seed], "classifier_from": base_tag, "baseline_tag": base_tag,
                                  "note": "detectors retrained at another image size; classifier reused from the base run"})
    preflight_task(need_kaggle=not outputs_dir)
    if outputs_dir:
        pl.copy_manual_outputs(Path(outputs_dir), outputs)
    else:
        print(train_task(mcfg, jobs, str(work), str(outputs), resume))
    print(import_task(str(outputs), jobs, str(work / tag)))
    if compare.run(compare.parse_args(["--tag", tag, "--baseline-tag", base_tag, "--bootstrap", str(bootstrap)])) != 0:
        raise RuntimeError("the comparison failed")
    report = resolve("artifacts/reports/comparison") / f"phase8_comparison_{tag}_val_only.md"
    print(f"Tuning report: {report}")
    reports.publish(report, "tuning", f"detectors at {imgsz} px compared with the standard models")
    return str(report)
