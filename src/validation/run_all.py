"""Run every validation stage in the right order. Stops at the first failing stage.

    python -m src.validation.run_all
    python -m src.validation.run_all --fast          (skip re-hashing the image files)
    python -m src.validation.run_all --with-overlays (also redraw the review sheets)

Order (each stage needs the output of the ones before it):
  validate -> near_duplicates -> curate -> label_consistency -> review_candidates
  -> letterbox -> bias_checks
Exit code 0 = every stage passed, non-zero = a stage failed (the pipeline must stop).
Writes artifacts/reports/pipeline_summary.json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from typing import Callable

from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

STAGE_MODULES = [
    ("validate", "src.validation.run_validation"),
    ("near_duplicates", "src.validation.near_duplicates"),
    ("curate", "src.validation.curate"),
    ("label_consistency", "src.validation.label_consistency"),
    ("review_candidates", "src.validation.review_candidates"),
    ("letterbox", "src.validation.letterbox"),
    ("bias_checks", "src.validation.bias_checks"),
]
OPTIONAL_MODULES = [("overlays", "src.validation.overlays")]


def _stage(module_name: str, argv: list[str]) -> Callable[[], int]:
    """A function that imports the stage and runs it with the given command-line arguments."""
    def call() -> int:
        module = importlib.import_module(module_name)
        return module.run(module.parse_args(argv))
    return call


def build_stages(config_path: str, fast: bool = False, overlays: bool = False) -> list[tuple[str, Callable[[], int]]]:
    stages = []
    for name, module_name in STAGE_MODULES + (OPTIONAL_MODULES if overlays else []):
        argv = ["--config", config_path]
        if fast and name == "validate":
            argv.append("--no-checksums")
        stages.append((name, _stage(module_name, argv)))
    return stages


def run_pipeline(stages: list[tuple[str, Callable[[], int]]]) -> tuple[int, list[dict]]:
    """Run stages in order. Stops at the first stage that returns non-zero or raises an error."""
    results: list[dict] = []
    overall = 0
    for name, func in stages:
        print(f"\n######## STAGE: {name} ########")
        started = time.time()
        error = ""
        try:
            code = int(func() or 0)
        except Exception as exc:                      # a crash counts as a failure
            code = 1
            error = f"{type(exc).__name__}: {exc}"
            print(f"ERROR in stage {name}: {error}")
        results.append({"stage": name, "exit_code": code,
                        "seconds": round(time.time() - started, 1), "error": error})
        if code != 0:
            overall = code
            break
    return overall, results


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stages = build_stages(args.config, fast=args.fast, overlays=args.with_overlays)
    overall, results = run_pipeline(stages)
    done = {r["stage"] for r in results}
    not_run = [name for name, _ in stages if name not in done]

    summary = {"generated_utc": utc_now(), **git_info(), "status": "PASS" if overall == 0 else "FAIL",
               "fast_mode": bool(args.fast), "stages": results, "not_run": not_run}
    write_text_atomic(resolve(cfg["paths"]["reports_dir"]) / "pipeline_summary.json", json.dumps(summary, indent=2))

    print("\n==================== PIPELINE SUMMARY ====================")
    for r in results:
        print(f"{r['stage']:20s} exit={r['exit_code']}  {r['seconds']:6.1f}s  {r['error']}")
    for name in not_run:
        print(f"{name:20s} NOT RUN (an earlier stage failed)")
    print(f"STATUS: {summary['status']}   (code commit {summary['git_commit']}, code changed since commit: {summary['git_dirty']})")
    return overall


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all validation stages in order")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--fast", action="store_true", help="skip re-hashing the raw image files")
    p.add_argument("--with-overlays", action="store_true", help="also regenerate the review sheets")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))