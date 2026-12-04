"""One-class detector dataset ("sign") for the two-stage architecture.

Architecture 2 uses a detector that only finds signs; ConvNeXt then decides Reflective or
Non-Reflective on each crop. This stage derives that dataset from the two-class detector dataset
built in Phase 5: the SAME images, the SAME boxes, the SAME splits, with every class id set to 0.
Both architectures are therefore trained and tested on identical pictures.

Reads : data/processed/yolo/{images,labels}/<split>/
Writes: data/processed_signs/{images,labels}/<split>/, data/processed_signs/data.yaml,
        artifacts/reports/signs_dataset_report.json

The stage reads the files back and fails if an image differs from its source, or if the boxes
differ in any way other than the class id.

    python -m src.models.signs_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from src.validation.common import PROJECT_ROOT, git_info, load_config, resolve, utc_now, write_text_atomic

SPLITS = ("train", "val", "test")


def convert_label_text(text: str) -> str:
    """Set the class id of every line to 0, keeping the box fields exactly as they are."""
    lines = []
    for line in text.splitlines():
        parts = line.split()
        if parts:
            lines.append(" ".join(["0"] + parts[1:]))
    return "\n".join(lines) + "\n"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(src: Path, dst: Path) -> list[str]:
    """Compare the two datasets file by file."""
    problems = []
    for split in SPLITS:
        src_images = {p.name for p in (src / "images" / split).glob("*.jpg")}
        dst_images = {p.name for p in (dst / "images" / split).glob("*.jpg")}
        if src_images != dst_images:
            problems.append(f"{split}: image lists differ ({len(src_images ^ dst_images)} files)")
        for name in sorted(src_images & dst_images):
            if sha256_of(src / "images" / split / name) != sha256_of(dst / "images" / split / name):
                problems.append(f"{split}/{name}: image bytes differ")
            a = (src / "labels" / split / (Path(name).stem + ".txt")).read_text(encoding="utf-8").split("\n")
            b = (dst / "labels" / split / (Path(name).stem + ".txt")).read_text(encoding="utf-8").split("\n")
            a, b = [x.split()[1:] for x in a if x.strip()], [x.split() for x in b if x.strip()]
            if len(a) != len(b) or any(y[0] != "0" or y[1:] != x for x, y in zip(a, b)):
                problems.append(f"{split}/{name}: boxes differ other than the class id")
    return problems


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    scfg = cfg["signs_dataset"]
    src = resolve(cfg["processing"]["out_dir"]) / "yolo"
    dst = resolve(scfg["out_dir"])
    reports_dir = resolve(cfg["paths"]["reports_dir"])
    if not (src / "data.yaml").is_file():
        print(f"ERROR: {src / 'data.yaml'} not found. Run the process stage first.")
        return 1
    protected = {PROJECT_ROOT, src, resolve(cfg["processing"]["out_dir"]), resolve(cfg["paths"]["raw_dir"]),
                 resolve(cfg["paths"]["validated_dir"])}
    if dst in protected or any(dst in p.parents for p in protected):
        print(f"ERROR: signs_dataset.out_dir {dst} would delete source data.")
        return 1

    if dst.exists():
        shutil.rmtree(dst)
    counts = {}
    for split in SPLITS:
        (dst / "images" / split).mkdir(parents=True)
        (dst / "labels" / split).mkdir(parents=True)
        images = sorted((src / "images" / split).glob("*.jpg"))
        boxes = 0
        for image in images:
            shutil.copyfile(image, dst / "images" / split / image.name)
            label_text = (src / "labels" / split / (image.stem + ".txt")).read_text(encoding="utf-8")
            converted = convert_label_text(label_text)
            boxes += converted.count("\n")
            (dst / "labels" / split / (image.stem + ".txt")).write_text(converted, encoding="utf-8", newline="\n")
        counts[split] = {"images": len(images), "boxes": boxes}
    write_text_atomic(dst / "data.yaml",
                      "# 'path' is left out on purpose: Ultralytics then uses the folder of this file\n"
                      f"train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: {scfg['class_name']}\n")

    problems = verify(src, dst)
    report = {"generated_utc": utc_now(), **git_info(), "class_name": scfg["class_name"], "counts": counts,
              "problems": problems, "verdict": "FAIL" if problems else "PASS"}
    write_text_atomic(reports_dir / "signs_dataset_report.json", json.dumps(report, indent=2))
    print("=== One-class sign dataset ===")
    for split in SPLITS:
        print(f"{split:6s} images={counts[split]['images']:4d} boxes={counts[split]['boxes']:4d}")
    print(f"VERDICT: {report['verdict']}")
    for problem in problems[:20]:
        print("  PROBLEM:", problem)
    return 1 if problems else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the one-class sign dataset from the two-class one")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
