"""Pure helpers: reading uploads, building the tables and downloads, comparing two models. No Streamlit in here (so they are testable)."""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import PurePosixPath

from PIL import Image

from src.serving import preprocess
from src.serving.draw import draw_boxes

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}


def content_type(name: str) -> str | None:
    return IMAGE_TYPES.get(PurePosixPath(name).suffix.lower()) or None


def expand_zip(data: bytes, max_uncompressed_mb: float, max_files: int) -> tuple[list[tuple[str, bytes]], list[str]]:
    """(pictures, notes). Skips folders, hidden/macOS files and non-pictures; refuses a zip that would unpack too large."""
    notes, found = [], []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = [i for i in z.infolist() if not i.is_dir() and content_type(i.filename)
                 and "__MACOSX" not in i.filename and not PurePosixPath(i.filename).name.startswith(".")]
        if sum(i.file_size for i in infos) > max_uncompressed_mb * 1024 * 1024:
            raise ValueError(f"the zip unpacks to more than {max_uncompressed_mb:g} MB; split it into smaller zips")
        for info in infos[:max_files]:
            found.append((PurePosixPath(info.filename).name, z.read(info)))
        if len(infos) > max_files:
            notes.append(f"{len(infos) - max_files} pictures beyond the limit of {max_files} were skipped")
    return found, notes


def annotated_png(data: bytes, detections: list[dict]) -> bytes:
    return draw_boxes(preprocess.load_upright_rgb(io.BytesIO(data)), detections)


def rows(results: list[dict], review_below: float) -> list[dict]:
    """One row per detection (plus one row per picture that had none, or failed), ready for a table or CSV."""
    out = []
    for r in results:
        base = {"file": r["filename"], "model": r.get("model_label", ""), "request_id": r.get("request_id", "")}
        if not r["ok"]:
            out.append({**base, "label": "", "score": "", "x0": "", "y0": "", "x1": "", "y1": "", "review": "", "note": f"failed: {r['error']}"})
        elif not r["detections"]:
            out.append({**base, "label": "", "score": "", "x0": "", "y0": "", "x1": "", "y1": "", "review": "", "note": "no sign found"})
        for d in (r.get("detections") or []):
            x0, y0, x1, y1 = (round(v) for v in d["box"])
            out.append({**base, "label": d["label"], "score": round(d["score"], 3), "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "review": "yes" if d["score"] < review_below else "", "note": ""})
    return out


def to_csv(table: list[dict]) -> bytes:
    if not table:
        return b""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    return buffer.getvalue().encode("utf-8-sig")                       # BOM so Excel opens it with the right encoding


def to_json(run: dict) -> bytes:
    return json.dumps(run, indent=2, default=str).encode("utf-8")


def annotated_zip(run: dict, uploads: dict[str, bytes]) -> bytes:
    """All annotated pictures of a run in one zip (names: <original>_annotated.png)."""
    out, used = io.BytesIO(), set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for r in run["results"]:
            if not r["ok"] or r["filename"] not in uploads:
                continue
            stem, name, n = PurePosixPath(r["filename"]).stem, None, 1
            name = f"{stem}_annotated.png"
            while name in used:
                n += 1
                name = f"{stem}_{n}_annotated.png"
            used.add(name)
            z.writestr(name, annotated_png(uploads[r["filename"]], r["detections"]))
    return out.getvalue()


def summarise(results: list[dict]) -> dict:
    done = [r for r in results if r["ok"]]
    counts: dict[str, int] = {}
    for r in done:
        for d in r["detections"]:
            counts[d["label"]] = counts.get(d["label"], 0) + 1
    seconds = [r["seconds"] for r in done]
    return {"images": len(results), "failed": len(results) - len(done), "signs": sum(counts.values()), "by_label": counts,
            "empty": sum(1 for r in done if not r["detections"]), "mean_seconds": sum(seconds) / len(seconds) if seconds else 0.0,
            "scores": [d["score"] for r in done for d in r["detections"]]}


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(a: list[dict], b: list[dict], threshold: float = 0.5) -> dict:
    """Pair boxes of two models by overlap. agree = same sign, same label; label_differs = same sign, other label; only_a / only_b = found by one model."""
    free, agree, differs, only_a = list(range(len(b))), [], [], []
    for da in sorted(a, key=lambda d: -d["score"]):
        best, best_iou = None, threshold
        for i in free:
            value = iou(da["box"], b[i]["box"])
            if value >= best_iou:
                best, best_iou = i, value
        if best is None:
            only_a.append(da)
            continue
        db = b[best]
        free.remove(best)
        (agree if da["label"] == db["label"] else differs).append({"a": da, "b": db, "iou": round(best_iou, 2)})
    return {"agree": agree, "label_differs": differs, "only_a": only_a, "only_b": [b[i] for i in free]}


def flatten_metrics(summary: dict | None) -> list[dict]:
    """A card's validation/test summary as table rows: metric, mean, std (a plain number has no std)."""
    out = []
    for key, value in (summary or {}).items():
        if isinstance(value, dict) and "mean" in value:
            if value["mean"] is not None:
                out.append({"metric": key, "value": float(value["mean"]), "std": float(value["std"]) if value.get("std") is not None else None})
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out.append({"metric": key, "value": float(value), "std": None})
    return out


def pil_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def flatten_dict(data: dict | None, prefix: str = "") -> list[dict]:
    """Nested settings as readable table rows: 'Item' (humanised key path) and 'Value' (lists joined, long numbers as they are)."""
    rows = []
    for key, value in (data or {}).items():
        name = f"{prefix} / {_human(key)}" if prefix else _human(key)
        if isinstance(value, dict):
            rows += flatten_dict(value, name)
        elif isinstance(value, (list, tuple)):
            rows.append({"Item": name, "Value": ", ".join(str(v) for v in value) if value else "none"})
        else:
            rows.append({"Item": name, "Value": "–" if value is None else str(value)})
    return rows


def _human(key: str) -> str:
    text = str(key).replace("_", " ").strip()
    return text[:1].upper() + text[1:]
