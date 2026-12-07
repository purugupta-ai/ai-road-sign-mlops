"""Phase 8 as a Prefect flow: compare the two architectures (and the old models) with one command.

    python -m src.orchestration.compare_run                       # newest full run, validation only (safe)
    python -m src.orchestration.compare_run --allow-test --legacy-single ... --legacy-stage1 ... --legacy-stage2 ...

Every stage is a Prefect task, so the Prefect dashboard shows it; the results land in MLflow (experiment "evaluation").
The test split is scored only when --allow-test is given, and only once per set of weights (a ledger enforces it).
"""
from __future__ import annotations

from pathlib import Path

from prefect import flow, get_run_logger, task

from src.evaluation import compare
from src.orchestration import reports
from src.orchestration import pipeline as pl
from src.validation.common import resolve


def newest_full_tag(work_dir: Path) -> str | None:
    tags = sorted((d.name for d in work_dir.glob("full_*") if d.is_dir()), reverse=True)
    return tags[0] if tags else None


def problems_before_starting(tag: str, seeds: list[int], legacy_paths: list[str]) -> list[str]:
    """Missing trained models or legacy files, found in seconds instead of after an hour of scoring."""
    mcfg = pl.load_model_config()
    work = resolve(mcfg["orchestration"]["work_dir"])
    outputs = pl.resolve_outputs(work / tag / "outputs") if (work / tag).is_dir() else None
    problems = []
    if outputs is None:
        return [f"no outputs for run '{tag}' under {work}; run the training first (python -m src.orchestration.run)"]
    from src.orchestration import kaggle_runner as kr
    info = pl.read_run_info(work / tag)                                    # a tuning run: other image size, classifier from the base run
    seeds = list(info.get("seeds") or seeds)
    classifier_outputs = outputs
    if info.get("classifier_from"):
        base = work / info["classifier_from"]
        classifier_outputs = pl.resolve_outputs(base / "outputs") if base.is_dir() else None
        if classifier_outputs is None:
            return [f"the base run '{info['classifier_from']}' (source of the classifier) was not found under {work}"]
    wanted = []
    for seed in seeds:
        names = pl.run_names(seed, info.get("imgsz"))
        wanted += [(f"architecture 1, seed {seed}", names["arch1"], "weights/best.pt", outputs),
                   (f"architecture 2 detector, seed {seed}", names["arch2"], "weights/best.pt", outputs),
                   (f"architecture 2 classifier, seed {seed}", names["classifier"], "best.pt", classifier_outputs)]
    for label, run_name, weights, root in wanted:
        try:
            run_dir = pl.find_run_dir(root, run_name)
        except kr.KaggleError:
            problems.append(f"{label}: no run folder '{run_name}' under {root / 'runs'}")
            continue
        if not (run_dir / weights).is_file():
            problems.append(f"{label}: weights file missing: {run_dir / weights}")
    problems += [f"legacy file not found: {p}" for p in legacy_paths if p and not Path(p).is_file()]
    return problems


@task(name="check models and files")
def check_task(tag: str, seeds: list[int], legacy_paths: list[str]) -> None:
    problems = problems_before_starting(tag, seeds, legacy_paths)
    if problems:
        raise RuntimeError("Cannot start: " + "; ".join(problems))


@task(name="score validation split")
def validation_task(argv: list[str]) -> None:
    if compare.run(compare.parse_args(argv)) != 0:
        raise RuntimeError("validation comparison failed")


@task(name="score test split (once per weights)")
def test_task(argv: list[str]) -> None:
    if compare.run(compare.parse_args(argv + ["--allow-test"])) != 0:
        raise RuntimeError("test comparison failed")


@flow(name="road-sign-comparison", log_prints=True)
def comparison_flow(tag: str = "", allow_test: bool = False, force_rescore: bool = False, bootstrap: int = 2000,
                    legacy_args: list[str] | None = None, only_ids: str = "") -> str:
    mcfg = pl.load_model_config()
    work = resolve(mcfg["orchestration"]["work_dir"])
    tag = tag or newest_full_tag(work) or ""
    if not tag:
        raise RuntimeError("no full training run found; run: python -m src.orchestration.run --profile full")
    legacy_args = list(legacy_args or [])
    seeds = list(mcfg["orchestration"]["profiles"]["full"]["seeds"])
    legacy_paths = [legacy_args[i + 1] for i, a in enumerate(legacy_args[:-1]) if a in ("--legacy-single", "--legacy-stage1", "--legacy-stage2")]
    get_run_logger().info(f"comparing run {tag}")
    check_task(tag, seeds, legacy_paths)
    base = ["--tag", tag, "--bootstrap", str(bootstrap)] + legacy_args + (["--only-ids", only_ids] if only_ids else [])
    validation_task(base)
    if allow_test:
        test_task(base + (["--force-rescore"] if force_rescore else []))
    name = f"phase8_comparison_{tag}" + ("_clean" if only_ids else "") + ("" if allow_test else "_val_only")
    report = resolve("artifacts/reports/comparison") / f"{name}.md"
    print(f"Report: {report}")
    reports.publish(report, "comparison", "architecture comparison")
    return str(report)
