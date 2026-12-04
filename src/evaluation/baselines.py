"""Shortcut baselines, fitted on TRAIN and scored on VAL and TEST.

Phase 4 showed that the class can partly be guessed from where a picture came from and how big
the sign is, without looking at reflectivity at all. A model only counts if it beats these
guesses. Each baseline predicts, for the cell its object falls in (for example "source family d_digits,
box area 0.05-0.2"), the majority class of the TRAIN objects in that cell; an unseen cell gets the
overall TRAIN majority. The ground-truth boxes are given, so this measures the classification
shortcut only.

Reads : data/validated/labels_curated.csv, data/splits/split_assignments.csv
Writes: artifacts/reports/baselines_report.md and .json  (and one MLflow run per baseline)

    python -m src.evaluation.baselines
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.metrics import classification_report
from src.validation.bias_checks import area_bin, classify_family, compile_families
from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

BASELINES = ("majority class", "source family", "box area", "source family + box area")


def cell_key(baseline: str, family: str, area: str) -> str:
    return {"majority class": "all", "source family": family, "box area": area,
            "source family + box area": f"{family}|{area}"}[baseline]


def fit_and_score(rows: list[dict], labels: list[str], positive: str) -> dict:
    """rows carry split, label, family, area. Returns {baseline: {split: classification_report}}."""
    result = {}
    for baseline in BASELINES:
        cells: dict[str, Counter] = defaultdict(Counter)
        overall = Counter()
        for r in rows:
            if r["split"] == "train":
                cells[cell_key(baseline, r["family"], r["area"])][r["label"]] += 1
                overall[r["label"]] += 1
        fallback = max(sorted(overall), key=lambda c: overall[c])
        majority = {k: max(sorted(c), key=lambda lab: c[lab]) for k, c in cells.items()}
        result[baseline] = {}
        for split in ("train", "val", "test"):
            chosen = [r for r in rows if r["split"] == split]
            truth = [r["label"] for r in chosen]
            predicted = [majority.get(cell_key(baseline, r["family"], r["area"]), fallback) for r in chosen]
            result[baseline][split] = classification_report(truth, predicted, labels, positive)
    return result


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def report_markdown(report: dict) -> str:
    positive = report["positive_class"]
    out = ["# Shortcut baselines", "",
           f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (code changed since commit: {report.get('git_dirty')})",
           f"- Positive class: {positive}. Fitted on train objects, scored on val and test objects with the true boxes given.", "",
           "A trained model must clearly beat these numbers on val and test, otherwise it may only have learned the shortcut.", ""]
    for split in ("val", "test"):
        n_pos = next(iter(report["scores"].values()))[split]["positive"]["objects"]
        out += [f"## {split} ({n_pos} {positive} objects)", "",
                f"| baseline | accuracy | balanced accuracy | {positive} recall | {positive} precision |", "|---|---|---|---|---|"]
        for name, by_split in report["scores"].items():
            r = by_split[split]
            pos = r["positive"]
            lo, hi = pos["recall_ci"]
            out.append(f"| {name} | {r['accuracy']} | {r['balanced_accuracy']} | {pos['recall']} ({lo} to {hi}) | {pos['precision']} |")
        out.append("")
    return "\n".join(out)


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    validated, reports_dir = resolve(cfg["paths"]["validated_dir"]), resolve(cfg["paths"]["reports_dir"])
    split_path = resolve(cfg["split"]["out_dir"]) / "split_assignments.csv"
    for needed in (validated / "labels_curated.csv", split_path):
        if not needed.is_file():
            print(f"ERROR: {needed} not found. Run the earlier stages first.")
            return 1
    labels = [cfg["class_names"][k] for k in sorted(cfg["class_names"])]
    positive = cfg["positive_class"]
    families = compile_families(cfg["source_families"])
    split_of = {r["image_id"]: r["split"] for r in read_rows(split_path)}
    rows = []
    for o in read_rows(validated / "labels_curated.csv"):
        if split_of.get(o["image_id"]) in ("train", "val", "test"):
            rows.append({"split": split_of[o["image_id"]], "label": o["label"],
                         "family": classify_family(o["image_name"], families),
                         "area": area_bin(float(o["area_ratio"]), cfg["bias"]["area_bins"])})
    scores = fit_and_score(rows, labels, positive)
    report = {"generated_utc": utc_now(), **git_info(), "positive_class": positive, "scores": scores}
    write_text_atomic(reports_dir / "baselines_report.json", json.dumps(report, indent=2))
    write_text_atomic(reports_dir / "baselines_report.md", report_markdown(report))

    print("=== Shortcut baselines (fit on train, scored on val / test) ===")
    for name, by_split in scores.items():
        for split in ("val", "test"):
            r = by_split[split]
            print(f"{name:26s} {split:4s} balanced_acc={r['balanced_accuracy']}  {positive} recall={r['positive']['recall']} "
                  f"precision={r['positive']['precision']}")
    if not args.no_mlflow:
        from src.tracking.mlflow_utils import log_baselines
        log_baselines(args.model_config, scores, positive, git_info())
        print("Logged to MLflow.")
    print(f"Report: {reports_dir / 'baselines_report.md'}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit shortcut baselines on train, score on val and test")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
