"""Final comparison of the architectures (and the legacy models) on one common set of images.

What makes it fair:
  * every model scores the SAME images with the SAME matching rule (IoU 0.5) and the same limits
    (at most max_det predictions per image, confidence floor min_conf);
  * each model gets its own operating confidence, chosen on the VALIDATION split (best F1 of the
    positive class) and then applied unchanged to the test split;
  * the test split is scored once per set of weights (see predictions.py);
  * seeds are averaged, and differences between architectures come with a paired bootstrap interval
    over the images, because 58 positive test objects leave a wide margin.

    python -m src.evaluation.compare --tag full_20261205_125817              (validation only)
    python -m src.evaluation.compare --tag full_20261205_125817 --allow-test  (adds the test split)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from src.evaluation.evaluate import load_ground_truth, predict_arch1, predict_arch2
from src.evaluation.metrics import evaluate_by_group, evaluate_detections, match, ratio
from src.evaluation.predictions import ModelSpec, ensure_predictions, predictions_of
from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

THRESHOLDS = [round(0.05 + 0.01 * i, 2) for i in range(91)]          # 0.05 ... 0.95


# ----------------------------------------------------------------------- per-image counts and thresholds
def image_counts(item: dict, label: str, iou_threshold: float, conf: float) -> tuple[int, int, int]:
    """(true objects, predictions kept, true positives) of one class in one image."""
    gts = [g for g in item["gt"] if g[1] == label]
    preds = [p for p in item["pred"] if p[2] == label]
    kept = [m for m in match(gts, preds, iou_threshold, same_class=False) if m[0] >= conf]
    return len(gts), len(kept), sum(1 for m in kept if m[1] is not None)


def f1_of(tp: int, n_gt: int, n_pred: int) -> float:
    recall, precision = tp / n_gt if n_gt else 0.0, tp / n_pred if n_pred else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def choose_threshold(images: dict, label: str, iou_threshold: float, default: float = 0.25, grid=THRESHOLDS) -> dict:
    """Confidence with the best F1 of the positive class. Ties go to the one closest to the default."""
    best = None
    for conf in grid:
        counts = [image_counts(item, label, iou_threshold, conf) for item in images.values()]
        n_gt, n_pred, tp = (sum(c[k] for c in counts) for k in range(3))
        score = f1_of(tp, n_gt, n_pred)
        key = (round(score, 6), -abs(conf - default))
        if best is None or key > best[0]:
            best = (key, conf, score)
    return {"conf": best[1], "f1": round(best[2], 4)}


def size_edges(labels_dir: Path) -> list[float]:
    """Tercile edges of the object size (share of the image area) in the TRAIN labels, so the groups are fixed before any test scoring."""
    areas = sorted(float(line.split()[3]) * float(line.split()[4])
                   for f in labels_dir.glob("*.txt") for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
    return [areas[len(areas) // 3], areas[2 * len(areas) // 3]]


def size_group(box, size, edges: list[float]) -> str:
    share = (box[2] - box[0]) * (box[3] - box[1]) / (size[0] * size[1])
    return "small" if share < edges[0] else "medium" if share < edges[1] else "large"


def by_size(images: dict, sizes: dict, edges: list[float], positive: str, iou_threshold: float, conf: float) -> dict:
    """Per size group: objects, share found (any class), class right when found, positive-class recall."""
    table = defaultdict(lambda: {"objects": 0, "found": 0, "right": 0, "positive_objects": 0, "positive_tp": 0})
    for image_id, item in images.items():
        kept = [p for p in item["pred"] if p[1] >= conf]
        matched = match(item["gt"], kept, iou_threshold, same_class=False)
        gt_hit = {m[1]: m for m in matched if m[1] is not None}
        pos_gts = [(i, g) for i, g in enumerate(item["gt"]) if g[1] == positive]
        pos_matched = match([g for _, g in pos_gts], [p for p in kept if p[2] == positive], iou_threshold, same_class=False)
        pos_hit = {m[1] for m in pos_matched if m[1] is not None}
        for index, (box, cls) in enumerate(item["gt"]):
            row = table[size_group(box, sizes[image_id], edges)]
            row["objects"] += 1
            if index in gt_hit:
                row["found"] += 1
                row["right"] += gt_hit[index][2] == cls
        for local, (index, (box, _)) in enumerate(pos_gts):
            row = table[size_group(box, sizes[image_id], edges)]
            row["positive_objects"] += 1
            row["positive_tp"] += local in pos_hit
    return {g: {**v, "found_rate": ratio(v["found"], v["objects"]), "class_right_when_found": ratio(v["right"], v["found"]),
                "positive_recall": ratio(v["positive_tp"], v["positive_objects"])} for g, v in sorted(table.items())}


# ----------------------------------------------------------------------- bootstrap and aggregation
def metrics_from_counts(counts) -> dict:
    n_gt, n_pred, tp = (sum(c[k] for c in counts) for k in range(3))
    return {"recall": tp / n_gt if n_gt else None, "precision": tp / n_pred if n_pred else None, "f1": f1_of(tp, n_gt, n_pred)}


def bootstrap_difference(counts_a: list[list[tuple]], counts_b: list[list[tuple]], n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over images of (A - B) for recall, precision and F1.

    counts_x = one list of per-image (n_gt, n_pred, tp) per seed; seeds are averaged inside every resample."""
    rng = random.Random(seed)
    images = len(counts_a[0])
    draws = {"recall": [], "precision": [], "f1": []}
    for _ in range(n):
        index = [rng.randrange(images) for _ in range(images)]
        mean = {}
        for tag, group in (("a", counts_a), ("b", counts_b)):
            per_seed = [metrics_from_counts([c[i] for i in index]) for c in group]
            mean[tag] = {k: (statistics.mean(m[k] for m in per_seed) if all(m[k] is not None for m in per_seed) else None)
                         for k in draws}
        for k in draws:
            if mean["a"][k] is not None and mean["b"][k] is not None:
                draws[k].append(mean["a"][k] - mean["b"][k])
    out = {}
    for k, values in draws.items():
        values.sort()
        out[k] = {"difference": round(statistics.mean(values), 4) if values else None,
                  "low": round(values[int(0.025 * len(values))], 4) if values else None,
                  "high": round(values[int(0.975 * len(values)) - 1], 4) if values else None,
                  "a_better_in": round(sum(v > 0 for v in values) / len(values), 3) if values else None}
    return out


def mean_std(values: list) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None}
    return {"mean": round(statistics.mean(values), 4), "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0}


# ----------------------------------------------------------------------- models
def model_specs(tag: str, seeds: list[int], work_dir: Path, extra: list[ModelSpec], baseline_tag: str = "") -> dict[str, list[ModelSpec]]:
    """Group the trained models of one pipeline run (and optional legacy models) by architecture.

    A tuning run (run_info.json next to its outputs) trained only the detectors, at another image size: its classifier
    comes from the base run, and its models get their own ids and an imgsz option, so nothing is mixed up in the caches.
    baseline_tag adds the standard models of that run as extra groups (for a side-by-side reading in the report)."""
    from src.orchestration import pipeline as pl
    info = pl.read_run_info(work_dir / tag)
    outputs = pl.resolve_outputs(work_dir / tag / "outputs")
    imgsz = info.get("imgsz")
    classifier_outputs = pl.resolve_outputs(work_dir / info["classifier_from"] / "outputs") if info.get("classifier_from") else outputs
    prefix = f"imgsz{imgsz}_" if imgsz else ""
    options = {"imgsz": int(imgsz)} if imgsz else {}
    groups = {"1": [], "2": []}
    for seed in seeds:
        names = pl.run_names(seed, imgsz)
        groups["1"].append(ModelSpec(f"arch1_{prefix}seed{seed}", "arch1", {"detector": str(pl.find_run_dir(outputs, names["arch1"]) / "weights" / "best.pt")}, dict(options)))
        groups["2"].append(ModelSpec(f"arch2_{prefix}seed{seed}", "arch2", {
            "detector": str(pl.find_run_dir(outputs, names["arch2"]) / "weights" / "best.pt"),
            "classifier": str(pl.find_run_dir(classifier_outputs, names["classifier"]) / "best.pt")}, dict(options)))
    if baseline_tag:
        base = model_specs(baseline_tag, seeds, work_dir, [])
        for group in ("1", "2"):
            for spec in base[group]:
                extra = [*extra, spec]                               # same id, weights and options: its saved predictions are reused
    for spec in extra:
        groups.setdefault(spec.model_id, []).append(spec)
    return groups


def make_predictor_factory(cfg: dict, mcfg: dict, class_names: dict, device: str):
    """spec -> function(items, log) producing predictions for that kind of model."""
    ecfg = mcfg["evaluation"]
    imgsz = mcfg["detector"]["imgsz"]

    def factory(spec: ModelSpec):
        def run(items, log):
            from ultralytics import YOLO
            size = int(spec.options.get("imgsz", imgsz)) if spec.kind in ("arch1", "arch2") else imgsz
            if spec.kind == "arch1":
                return predict_arch1(YOLO(spec.weights["detector"]), items, size, float(ecfg["min_conf"]), device, class_names,
                                     int(ecfg.get("max_det", 50)), log), 0
            if spec.kind == "arch2":
                import torch
                from src.models.classifier import build_convnext_tiny, eval_transform
                from src.models.two_stage import TwoStagePredictor, ultralytics_detect_fn
                meta = json.loads(Path(spec.weights["classifier"]).with_name("classifier.json").read_text(encoding="utf-8"))
                classifier = build_convnext_tiny(len(class_names), pretrained=False)
                classifier.load_state_dict(torch.load(spec.weights["classifier"], map_location="cpu"))
                predictor = TwoStagePredictor(
                    ultralytics_detect_fn(YOLO(spec.weights["detector"]), size, float(ecfg["min_conf"]), device, int(ecfg.get("max_det", 50))),
                    classifier, eval_transform(int(meta["image_size"])), class_names, float(cfg["processing"]["crop_margin"]),
                    int(cfg["processing"]["min_crop_side_px"]), "cuda" if device != "cpu" else "cpu")
                return predict_arch2(predictor, items, log)
            from src.evaluation import legacy
            return legacy.predict(spec, items, class_names, imgsz, float(ecfg["min_conf"]), int(ecfg.get("max_det", 50)), device, log)
        return run
    return factory


def to_images(items: dict, cache: dict) -> dict:
    preds = {i: [(tuple(p[:4]), p[4], p[5]) for p in v["pred"]] for i, v in cache["images"].items()}
    return {i: {"gt": items[i]["gt"], "pred": preds[i]} for i in items}


def score_split(groups: dict, split: str, items: dict, ctx: dict, thresholds: dict | None, allow_test: bool, force: bool, log) -> dict:
    """Predictions and metrics of every model on a split. thresholds=None means: choose them here (validation)."""
    positive, labels, iou_t, edges = ctx["positive"], ctx["labels"], ctx["iou"], ctx["edges"]
    result = {}
    for group, specs in groups.items():
        for spec in specs:
            cache = ensure_predictions(spec, split, items, ctx["factory"], allow_test, force, log)
            images = to_images(items, cache)
            sizes = {i: v["size"] for i, v in cache["images"].items()}
            chosen = thresholds[spec.model_id] if thresholds else choose_threshold(images, positive, iou_t, ctx["default_conf"])
            conf = chosen["conf"]
            counts = [image_counts(item, positive, iou_t, conf) for item in images.values()]
            metrics = evaluate_detections(images, labels, positive, iou_t, conf)
            result[spec.model_id] = {
                "group": group, "threshold": chosen, "metrics": metrics, "counts": counts,
                "at_default": evaluate_detections(images, labels, positive, iou_t, ctx["default_conf"])["positive"],
                "by_size": by_size(images, sizes, edges, positive, iou_t, conf),
                "by_family": evaluate_by_group(images, {i: ctx["family"].get(i, "unknown") for i in images}, labels, positive, iou_t, conf),
                "unclassified": cache.get("unclassified", 0), "seconds_per_image": cache.get("seconds_per_image")}
    return result


def summarise_groups(scores: dict) -> dict:
    """Mean and std over the seeds of every architecture (or single numbers for one-model groups)."""
    by_group = defaultdict(list)
    for model_id, s in scores.items():
        by_group[s["group"]].append(s)
    out = {}
    for group, rows in by_group.items():
        pos = [r["metrics"]["positive"] for r in rows]
        out[group] = {
            "models": len(rows),
            "recall": mean_std([p["recall"] for p in pos]), "precision": mean_std([p["precision"] for p in pos]),
            "f1": mean_std([f1_of(p["tp"], p["objects"], p["predicted"]) for p in pos]), "ap50": mean_std([p["ap50"] for p in pos]),
            "signs_found": mean_std([r["metrics"]["class_agnostic"]["recall"] for r in rows]),
            "class_right_when_found": mean_std([r["metrics"]["classification_of_found"]["accuracy"] for r in rows]),
            "threshold": mean_std([r["threshold"]["conf"] for r in rows]),
            "unclassified": mean_std([float(r["unclassified"]) for r in rows]),
            "recall_at_default": mean_std([r["at_default"]["recall"] for r in rows]),
            "precision_at_default": mean_std([r["at_default"]["precision"] for r in rows]),
            "by_size": {g: {k: mean_std([r["by_size"].get(g, {}).get(k) for r in rows])
                            for k in ("found_rate", "class_right_when_found", "positive_recall")} |
                        {"objects": rows[0]["by_size"].get(g, {}).get("objects", 0),
                         "positive_objects": rows[0]["by_size"].get(g, {}).get("positive_objects", 0)}
                        for g in ("small", "medium", "large")},
            "by_family": {fam: {"objects": rows[0]["by_family"][fam]["objects"], **{k: mean_std([r["by_family"][fam][k] for r in rows])
                                                                                  for k in ("recall", "precision")}}
                          for fam in rows[0]["by_family"]}}
    return out


def pairwise(scores: dict, group_a: str, group_b: str, n: int) -> dict:
    a = [s["counts"] for s in scores.values() if s["group"] == group_a]
    b = [s["counts"] for s in scores.values() if s["group"] == group_b]
    return bootstrap_difference(a, b, n) if a and b else {}


# ----------------------------------------------------------------------- report
def fmt(d: dict | None, digits: int = 3) -> str:
    if not d or d.get("mean") is None:
        return "-"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}" if d["std"] else f"{d['mean']:.{digits}f}"


def table(headers: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


class _Names(dict):
    """Readable group names; the standard models listed next to a tuning run (ids like arch1_seed42) say what they are."""

    def get(self, key, default=None):
        import re
        match = re.fullmatch(r"arch([12])_seed(\d+)", str(key))
        if key not in self and match:
            return f"baseline at the standard size: architecture {match[1]}, seed {match[2]}"
        return super().get(key, default if default is not None else key)


NAMES = _Names({"1": "1: YOLO26s alone (2 classes)", "2": "2: YOLO26s detector + ConvNeXt-Tiny"})


def split_section(title: str, summary: dict, scores: dict, boot: dict, positive: str) -> list[str]:
    out = [f"## {title}", "", f"### {positive}: mean ± std over seeds, at each model's own confidence threshold", ""]
    out += table(["model", "models", "threshold", "recall", "precision", "F1", "AP50", "signs found", "class right when found", "unclassified small"],
                 [[NAMES.get(g, g), s["models"], fmt(s["threshold"], 2), fmt(s["recall"]), fmt(s["precision"]), fmt(s["f1"]), fmt(s["ap50"]),
                   fmt(s["signs_found"]), fmt(s["class_right_when_found"]), fmt(s["unclassified"], 0)] for g, s in summary.items()])
    out += ["", f"At the default confidence 0.25: " + "; ".join(
        f"{NAMES.get(g, g)} recall {fmt(s['recall_at_default'])}, precision {fmt(s['precision_at_default'])}" for g, s in summary.items()), ""]
    if boot:
        out += ["### Architecture 1 minus architecture 2 (paired bootstrap over images, 95% interval)", ""]
        out += table(["metric", "difference", "95% interval", "share of resamples where 1 is better"],
                     [[k, v["difference"], f"{v['low']} to {v['high']}", v["a_better_in"]] for k, v in boot.items()])
        out += ["", "An interval that contains 0 means the data cannot tell the two apart.", ""]
    out += ["### By object size (size groups fixed from the training labels)", ""]
    for g, s in summary.items():
        out += [f"**{NAMES.get(g, g)}**", ""]
        out += table(["size", "objects", f"{positive} objects", "found", "class right when found", f"{positive} recall"],
                     [[size, v["objects"], v["positive_objects"], fmt(v["found_rate"]), fmt(v["class_right_when_found"]), fmt(v["positive_recall"])]
                      for size, v in s["by_size"].items()])
        out.append("")
    out += ["### By source family", ""]
    for g, s in summary.items():
        out += [f"**{NAMES.get(g, g)}**", ""]
        out += table(["family", f"{positive} objects", "recall", "precision"],
                     [[fam, v["objects"], fmt(v["recall"]), fmt(v["precision"])] for fam, v in s["by_family"].items()])
        out.append("")
    return out


LIMITS = [
    "Both architectures and every legacy model are scored on the same images with the same matching rule and the same prediction limits.",
    "The operating confidence of each model was chosen on the validation split and not changed for the test split. The test split was scored once per set of weights.",
    "The positive-class test set is small (58 objects), so every recall has an interval of roughly ±10 points. Differences smaller than that are not evidence.",
    "One source family (d_digits) holds most positive test objects, and video_frame and gtsrb images are absent from validation and test. Results say little about those sources.",
    "Legacy models were trained on older data. Images that were in their training data may be in this test set; that cannot be checked without their image list, and it would favour the legacy models.",
    "Models read the processed images (upright, black bars cut). The legacy models were trained on unprocessed images, which may disadvantage or advantage them.",
    "Validation scores of the ConvNeXt classifier are slightly optimistic because the best epoch was picked on validation; the test numbers are not affected.",
]


def report_markdown(report: dict) -> str:
    out = ["# Phase 8: comparison of the architectures", "", f"- Generated (UTC): {report['generated_utc']}",
           f"- Code commit: `{report.get('git_commit')}` (changed since commit: {report.get('git_dirty')})",
           f"- Training run: `{report['tag']}`, seeds {report['seeds']}, detector image size {report.get('detector_imgsz', 'standard')} px"
           + (f", compared with the standard models of `{report['baseline_tag']}`" if report.get("baseline_tag") else ""), f"- Positive class: {report['positive_class']}", "", "## Fairness and limits", ""]
    out += [f"- {line}" for line in LIMITS] + [""]
    out += [f"- Size group edges (share of image area, train terciles): {report['size_edges'][0]:.5f} and {report['size_edges'][1]:.5f}", ""]
    if report.get("test"):
        out += split_section("Test split (the headline result)", report["test"]["summary"], report["test"]["scores"], report["test"]["bootstrap"], report["positive_class"])
    out += split_section("Validation split (where the thresholds were chosen)", report["val"]["summary"], report["val"]["scores"], report["val"]["bootstrap"], report["positive_class"])
    if report.get("baselines"):
        out += ["## Shortcut baselines on the same split (objects already boxed, so not directly comparable)", ""]
        out += table(["baseline", "balanced accuracy", "recall", "precision"],
                     [[n, b["balanced_accuracy"], b["recall"], b["precision"]] for n, b in report["baselines"].items()]) + [""]
    return "\n".join(out)


def strip_counts(scores: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != "counts"} for k, v in scores.items()}


def load_only_ids(path: str | None) -> dict[str, set] | None:
    """{"val": [...], "test": [...]} written by src.evaluation.legacy_overlap, or None for every image."""
    if not path:
        return None
    return {split: set(ids) for split, ids in json.loads(Path(path).read_text(encoding="utf-8")).items()}


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    mcfg = yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    ecfg = mcfg["evaluation"]
    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    labels, positive = [class_names[i] for i in sorted(class_names)], cfg["positive_class"]
    from src.orchestration import pipeline as pl
    info = pl.read_run_info(resolve(mcfg["orchestration"]["work_dir"]) / args.tag)
    seeds = args.seeds or info.get("seeds") or mcfg["orchestration"]["profiles"][args.profile]["seeds"]
    yolo = resolve(cfg["processing"]["out_dir"]) / "yolo"
    with open(resolve(cfg["split"]["out_dir"]) / "split_assignments.csv", newline="", encoding="utf-8-sig") as fh:
        family = {r["image_id"]: r["source_family"] for r in csv.DictReader(fh)}
    from src.training.common import pick_device
    device = pick_device(args.device)
    from src.evaluation import legacy
    extra = legacy.specs_from_args(args)
    groups = model_specs(args.tag, seeds, resolve(mcfg["orchestration"]["work_dir"]), extra, args.baseline_tag)
    ctx = {"positive": positive, "labels": labels, "iou": float(ecfg["iou"]), "default_conf": float(ecfg["conf"]),
           "edges": size_edges(yolo / "labels" / "train"), "family": family,
           "factory": make_predictor_factory(cfg, mcfg, class_names, device)}

    val_items = load_ground_truth(yolo / "labels" / "val", yolo / "images" / "val", class_names)
    val_scores = score_split(groups, "val", val_items, ctx, None, False, False, print)
    thresholds = {m: s["threshold"] for m, s in val_scores.items()}          # always chosen on the whole validation split
    only = load_only_ids(args.only_ids)
    if only is not None:                                                     # report on the clean images only, same thresholds
        val_items = {i: v for i, v in val_items.items() if i in only.get("val", set())}
        val_scores = score_split(groups, "val", val_items, ctx, thresholds, False, False, print)
    report = {"generated_utc": utc_now(), **git_info(), "tag": args.tag, "seeds": seeds, "positive_class": positive,
              "detector_imgsz": info.get("imgsz") or mcfg["detector"]["imgsz"], "baseline_tag": args.baseline_tag or None,
              "size_edges": ctx["edges"], "thresholds": thresholds,
              "val": {"summary": summarise_groups(val_scores), "scores": strip_counts(val_scores),
                      "bootstrap": pairwise(val_scores, "1", "2", args.bootstrap)}}
    if args.allow_test:
        test_items = load_ground_truth(yolo / "labels" / "test", yolo / "images" / "test", class_names)
        if only is not None:
            test_items = {i: v for i, v in test_items.items() if i in only.get("test", set())}
        test_scores = score_split(groups, "test", test_items, ctx, thresholds, True, args.force_rescore, print)
        report["test"] = {"summary": summarise_groups(test_scores), "scores": strip_counts(test_scores),
                          "bootstrap": pairwise(test_scores, "1", "2", args.bootstrap)}
    baselines = resolve("artifacts/reports/baselines_report.json")
    if baselines.is_file():
        split_key = "test" if args.allow_test else "val"
        data = json.loads(baselines.read_text(encoding="utf-8"))["scores"]
        report["baselines"] = {n: {"balanced_accuracy": s[split_key]["balanced_accuracy"], "recall": s[split_key]["positive"]["recall"],
                                   "precision": s[split_key]["positive"]["precision"]} for n, s in data.items()}
    out_dir = resolve("artifacts/reports/comparison")
    name = f"phase8_comparison_{args.tag}" + ("_clean" if only is not None else "") + ("" if args.allow_test else "_val_only")
    write_text_atomic(out_dir / f"{name}.json", json.dumps(report, indent=2))
    write_text_atomic(out_dir / f"{name}.md", report_markdown(report))
    log_to_mlflow(report, mcfg, out_dir / f"{name}.md", out_dir / f"{name}.json", args)
    headline = report.get("test", report["val"])["summary"]
    for g, s in headline.items():
        print(f"{NAMES.get(g, g):45s} recall {fmt(s['recall'])}  precision {fmt(s['precision'])}  F1 {fmt(s['f1'])}  AP50 {fmt(s['ap50'])}")
    print(f"Report: {out_dir / (name + '.md')}")
    return 0


def log_to_mlflow(report: dict, mcfg: dict, md: Path, js: Path, args) -> None:
    import mlflow
    from src.tracking.mlflow_utils import configure, default_uri, flatten, load_settings
    settings = load_settings(args.model_config)
    experiment_id = configure(args.tracking_uri or default_uri(settings), settings["experiments"]["evaluation"])
    with mlflow.start_run(experiment_id=experiment_id, run_name=md.stem):
        mlflow.set_tags({"stage": "phase8_comparison", "tag": args.tag, "test_scored": str(bool(report.get("test"))),
                         "git_commit": str(report.get("git_commit"))})
        section = report.get("test", report["val"])["summary"]
        for group, s in section.items():
            for key in ("recall", "precision", "f1", "ap50", "signs_found", "class_right_when_found"):
                if s[key]["mean"] is not None:
                    mlflow.log_metric(f"{'test' if report.get('test') else 'val'}.{group}.{key}", s[key]["mean"])
        mlflow.log_artifact(str(md))
        mlflow.log_artifact(str(js))


def parse_args(argv=None) -> argparse.Namespace:
    from src.evaluation import legacy
    p = argparse.ArgumentParser(description="Phase 8 comparison on the common test set")
    p.add_argument("--tag", required=True, help="the pipeline run to compare, e.g. full_20261205_125817")
    p.add_argument("--profile", default="full")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--allow-test", action="store_true", help="also score the test split (once per set of weights)")
    p.add_argument("--force-rescore", action="store_true", help="re-score the test split for weights that already saw it")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--baseline-tag", default="", help="also list the standard models of this run (for a tuning run: the run it is compared with)")
    p.add_argument("--only-ids", help="score only the images listed in this file (from src.evaluation.legacy_overlap); thresholds stay as chosen on all validation images")
    p.add_argument("--device", default="auto")
    p.add_argument("--tracking-uri")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    legacy.add_arguments(p)
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
