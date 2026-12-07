"""Phase 9: put the trained models into the MLflow Model Registry, behind quality gates.

    python -m src.registry.register --tag full_20261205_125817
    python -m src.registry.register --tag full_20261205_125817 --approve           # allow a better model to replace production
    python -m src.registry.register --tag ... --legacy-single ... --legacy-stage1 ... --legacy-stage2 ...   # also record the old models

What happens:
  1. read the Phase 8 comparison report of the run (validation scores per seed, thresholds, bootstrap, test confirmation)
  2. per architecture: check the quality gates; the seed with the best validation F1 is the one that is registered
  3. register passing architectures as a new model version (weights + model_card.json with the operating confidence,
     class names, image size, data fingerprint and caveats), unless the same weights are already registered
  4. decide the aliases: production (served), challenger, pending-approval; a better model replaces an existing production
     model only with --approve
  5. legacy models, when given, are registered under their own names with the alias "reference": never served, flagged not comparable

Everything is written to artifacts/reports/registry_<tag>.md and .json and is visible in the MLflow UI under "Models".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from src.evaluation import compare, predictions
from src.registry import gates, store
from src.tracking.mlflow_utils import configure, default_uri, load_settings
from src.validation.common import git_info, load_config, resolve, utc_now, write_text_atomic

ARCH_GROUP = {"arch1": "1", "arch2": "2"}


def report_path(tag: str) -> Path:
    base = resolve("artifacts/reports/comparison")
    for name in (f"phase8_comparison_{tag}.json", f"phase8_comparison_{tag}_val_only.json"):
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(f"no comparison report for run '{tag}' in {base}; run the compare stage first")


def sha_of(files: dict[str, Path]) -> str:
    return hashlib.sha256("|".join(f"{k}:{store.file_sha256(Path(v))}" for k, v in sorted(files.items())).encode()).hexdigest()


def weight_files(spec) -> dict[str, Path]:
    files = {"detector.pt": Path(spec.weights["detector"])}
    if spec.kind == "arch2":
        classifier = Path(spec.weights["classifier"])
        files["classifier.pt"] = classifier
        files["classifier.json"] = classifier.with_name("classifier.json")
    return files


def model_card(arch: str, spec, report: dict, summary: dict, test_summary: dict | None, threshold: dict, cfg: dict, mcfg: dict,
               dataset: dict, files: dict[str, Path]) -> dict:
    card = {"architecture": arch, "model_id": spec.model_id, "training_run": report["tag"], "positive_class": report["positive_class"],
            "class_names": {int(k): v for k, v in cfg["class_names"].items()},
            "operating_confidence": threshold["conf"], "operating_confidence_chosen_on": "validation split (best positive-class F1)",
            "min_confidence": mcfg["evaluation"]["min_conf"], "max_detections": mcfg["evaluation"].get("max_det", 50),
            "detector_imgsz": int(spec.options.get("imgsz") or mcfg["detector"]["imgsz"]), "iou_for_matching": mcfg["evaluation"]["iou"],
            "preprocessing": "images must be upright (EXIF applied) and solid black bars cut, exactly as in src.processing.build_dataset",
            "validation": summary, "test": test_summary, "dataset": dataset,
            "caveats": ["the test split is small (58 positive objects): differences under about 10 points are not evidence",
                        "one source family (d_digits) dominates the Non-Reflective objects; video_frame and gtsrb are absent from validation and test",
                        "small signs are found less often (see the size table in the comparison report)"]}
    if arch == "arch2":
        meta = json.loads(files["classifier.json"].read_text(encoding="utf-8")) if files["classifier.json"].is_file() else {}
        card["classifier"] = {"image_size": meta.get("image_size", mcfg["classifier"]["image_size"]),
                              "crop_margin": cfg["processing"]["crop_margin"], "min_crop_side_px": cfg["processing"]["min_crop_side_px"],
                              "score": "detector confidence x classifier probability"}
    return card


def evidence(tag: str, args) -> dict:
    cfg, mcfg = load_config(args.config), yaml.safe_load(resolve(args.model_config).read_text(encoding="utf-8"))
    rcfg = gates.load_registry_config(args.registry_config)
    path = report_path(tag)
    report = json.loads(path.read_text(encoding="utf-8"))
    work = resolve(mcfg["orchestration"]["work_dir"])
    groups = compare.model_specs(tag, report["seeds"], work, [])
    dataset_file = resolve("artifacts/reports/dataset_version.json")
    dataset = json.loads(dataset_file.read_text(encoding="utf-8")) if dataset_file.is_file() else {"note": "no dataset_version.json (run the data stage)"}
    return {"cfg": cfg, "mcfg": mcfg, "rcfg": rcfg, "report": report, "report_path": path, "groups": groups, "dataset": dataset}


def assess(ev: dict) -> dict[str, dict]:
    """Per architecture: gates, chosen seed, files and the card."""
    report, rcfg = ev["report"], ev["rcfg"]
    out = {}
    for arch, group in ARCH_GROUP.items():
        specs = {s.model_id: s for s in ev["groups"][group]}
        scores = {m: s for m, s in report["val"]["scores"].items() if s["group"] == group}
        summary = report["val"]["summary"][group]
        test_summary = (report.get("test") or {}).get("summary", {}).get(group)
        provenance = bool(specs) and all(predictions.load_cache(s, "val", s.shas()) is not None for s in specs.values())
        results = gates.evaluate_gates(summary, test_summary, len(scores), len(specs), provenance, rcfg)
        chosen = gates.best_seed(scores) if scores else None
        item = {"arch": arch, "gates": results, "passed": gates.passed(results), "f1": summary["f1"]["mean"] or 0.0,
                "summary": summary, "test_summary": test_summary, "chosen": chosen}
        if chosen:
            files = weight_files(specs[chosen])
            item.update(files=files, weights_sha256=sha_of(files) if all(f.is_file() for f in files.values()) else None,
                        card=model_card(arch, specs[chosen], report, summary, test_summary, report["thresholds"][chosen], ev["cfg"],
                                        ev["mcfg"], ev["dataset"], files))
            p = scores[chosen]["metrics"]["positive"]
            item["chosen_f1"] = gates.f1_of(p["tp"], p["objects"], p["predicted"])
        out[arch] = item
    return out


def apply(client, experiment_id: str, ev: dict, assessed: dict, plan: dict) -> dict:
    names = ev["rcfg"]["models"]
    versions = {}
    plan["reused"] = []                                              # versions that already existed for exactly these weights
    for arch in plan["register"]:
        item = assessed[arch]
        store.ensure_model(client, names[arch], f"{arch}: road-sign reflectivity detector (see model_card.json in each version)")
        existing = store.find_version(client, names[arch], item["weights_sha256"])
        if existing is not None:
            versions[arch] = existing
            plan["reused"].append(arch)
            continue
        tags = {"architecture": arch, "training_run": ev["report"]["tag"], "seed_model": item["chosen"], "val_f1": round(item["f1"], 4),
                "weights_sha256": item["weights_sha256"], "gates": "passed", "dataset_fingerprint": ev["dataset"].get("fingerprint", "unknown")}
        metrics = {"val_f1_mean": item["f1"], "val_recall_mean": item["summary"]["recall"]["mean"],
                   "val_precision_mean": item["summary"]["precision"]["mean"], "val_ap50_mean": item["summary"]["ap50"]["mean"],
                   "operating_confidence": item["card"]["operating_confidence"]}
        versions[arch] = store.register_version(client, experiment_id, names[arch], item["files"], item["card"], tags, metrics,
                                                [ev["report_path"], ev["report_path"].with_suffix(".md")])
    for arch, version in versions.items():
        name = names[arch]
        if arch == plan["production"]:
            for other in ARCH_GROUP:
                if other != arch:
                    store.clear_alias(client, names[other], "production")
            store.move_alias(client, name, "production", version)
            store.clear_alias(client, name, "pending-approval")
        elif arch == plan["pending"]:
            store.move_alias(client, name, "pending-approval", version)
        elif arch in plan["challenger"] and store.aliases_of(client, name).get("production") != version:
            store.move_alias(client, name, "challenger", version)
    return versions


def register_legacy(client, experiment_id: str, ev: dict, args) -> dict:
    from src.evaluation import legacy
    specs = legacy.specs_from_args(args)
    overlap_file = resolve("artifacts/reports/legacy_overlap.json")
    overlap = json.loads(overlap_file.read_text(encoding="utf-8")).get("summary") if overlap_file.is_file() else None
    result = {}
    for spec in specs:
        name = ev["rcfg"]["models"][spec.model_id]
        files = {"detector.pt": Path(spec.weights["detector"])}
        if "classifier" in spec.weights:
            files["classifier.pt"] = Path(spec.weights["classifier"])
        sha = sha_of(files)
        store.ensure_model(client, name, "OLD model kept for reference only: trained on part of our validation and test data, not comparable")
        version = store.find_version(client, name, sha)
        if version is None:
            card = {"architecture": spec.model_id, "comparable": False, "training_data_overlap": overlap, "options": spec.options,
                    "note": "trained on older data; most of our validation and test images were in its training data"}
            tags = {"comparable": "false", "weights_sha256": sha, "architecture": spec.model_id}
            version = store.register_version(client, experiment_id, name, files, card, tags, {})
        store.move_alias(client, name, "reference", version)
        result[spec.model_id] = version
    return result


def report_markdown(tag: str, assessed: dict, plan: dict, versions: dict, legacy_versions: dict, current: dict | None, approve: bool) -> str:
    lines = [f"# Model registry: run {tag}", "", f"- Generated (UTC): {utc_now()}", f"- Approval given for replacing production: {approve}",
             f"- Production before this run: {current['arch'] + ' v' + str(current['version']) if current else 'none'}", ""]
    for arch, item in assessed.items():
        lines += [f"## {arch}: {'PASSED' if item['passed'] else 'FAILED'} the gates", "",
                  "| gate | result | value | limit |", "|---|---|---|---|"]
        for g in item["gates"]:
            value = "-" if g["value"] is None else (f"{g['value']:.3f}" if isinstance(g["value"], float) else g["value"])
            limit = f"{g['limit']:.3f}" if isinstance(g["limit"], float) else g["limit"]
            lines.append(f"| {g['name']} | {'ok' if g['ok'] else 'FAILED'} | {value} | {limit} |")
        lines.append("")
        if arch in versions:
            status = "already registered, unchanged" if arch in plan.get("reused", []) else "newly registered"
            lines.append(f"Version {versions[arch]} ({status}; weights of {item['chosen']}, operating confidence {item['card']['operating_confidence']}).")
            lines.append("")
    lines += ["## Decision", ""] + [f"- {r}" for r in plan["reasons"]]
    lines += [f"- production: {plan['production'] or 'unchanged'}", f"- challenger: {', '.join(plan['challenger']) or 'none'}",
              f"- waiting for approval: {plan['pending'] or 'none'}", ""]
    if legacy_versions:
        lines += ["## Legacy models (reference only, not comparable)", ""] + [f"- {k}: version {v}" for k, v in legacy_versions.items()] + [""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    ev = evidence(args.tag, args)
    assessed = assess(ev)
    settings = load_settings(args.model_config)
    uri = args.tracking_uri or default_uri(settings)
    client = store.client_for(uri)
    experiment_id = configure(uri, ev["rcfg"]["experiment"])
    current = store.current_production(client, {a: n for a, n in ev["rcfg"]["models"].items() if a in ARCH_GROUP})
    boot = ev["report"]["val"].get("bootstrap", {}).get("f1")
    plan = gates.decide({a: {"passed": i["passed"], "f1": i["f1"]} for a, i in assessed.items()}, current, boot, ev["rcfg"], args.approve)
    versions = apply(client, experiment_id, ev, assessed, plan)
    legacy_versions = register_legacy(client, experiment_id, ev, args)
    text = report_markdown(args.tag, assessed, plan, versions, legacy_versions, current, args.approve)
    out = resolve("artifacts/reports")
    summary = {"generated_utc": utc_now(), **git_info(), "tag": args.tag, "plan": plan, "versions": versions, "legacy_versions": legacy_versions,
               "gates": {a: i["gates"] for a, i in assessed.items()}}
    write_text_atomic(out / f"registry_{args.tag}.json", json.dumps(summary, indent=2))
    write_text_atomic(out / f"registry_{args.tag}.md", text)
    print(text)
    print(f"Report: {out / ('registry_' + args.tag + '.md')}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    from src.evaluation import legacy
    p = argparse.ArgumentParser(description="Register the trained models behind quality gates")
    p.add_argument("--tag", required=True)
    p.add_argument("--approve", action="store_true", help="allow a better model to replace the current production model")
    p.add_argument("--tracking-uri")
    p.add_argument("--config", default="configs/data_config.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    p.add_argument("--registry-config", default="configs/registry_config.yaml")
    legacy.add_arguments(p)
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
