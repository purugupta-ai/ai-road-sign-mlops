"""Per-picture features, computed the same way for the reference (validation) and for the live prediction log."""
from __future__ import annotations

import math

import pandas as pd

NON_REFLECTIVE = "Non-Reflective"
COLUMNS = ["megapixels", "aspect", "n_detections", "n_reflective", "n_non_reflective", "share_non_reflective", "mean_score", "min_score", "empty"]


def picture_features(width: int, height: int, detections: list[dict]) -> dict:
    """detections: [{"label", "score"}]. Score statistics are NaN for a picture without signs."""
    scores = [float(d["score"]) for d in detections]
    non = sum(d["label"] == NON_REFLECTIVE for d in detections)
    return {"megapixels": width * height / 1e6, "aspect": width / height if height else math.nan,
            "n_detections": len(detections), "n_reflective": len(detections) - non, "n_non_reflective": non,
            "share_non_reflective": non / len(detections) if detections else math.nan,
            "mean_score": sum(scores) / len(scores) if scores else math.nan, "min_score": min(scores) if scores else math.nan,
            "empty": 0 if detections else 1}


def frame_from_logs(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        w, h = r["image_size"]
        rows.append({**picture_features(w, h, r["detections"]), "time_utc": r["time_utc"], "version": r.get("version"),
                     "alias": r.get("alias"), "seconds": r.get("seconds"), "bars_cut": r.get("bars_cut"), "request_id": r.get("request_id")})
    return pd.DataFrame(rows, columns=COLUMNS + ["time_utc", "version", "alias", "seconds", "bars_cut", "request_id"])


def frame_from_cache(cache: dict, confidence: float) -> pd.DataFrame:
    """The saved predictions of a model on a split (src.evaluation.predictions), kept at the model's operating confidence."""
    rows = []
    for image_id, item in cache["images"].items():
        w, h = item["size"]
        detections = [{"label": p[5], "score": p[4]} for p in item["pred"] if p[5] is not None and p[4] >= confidence]
        rows.append({**picture_features(w, h, detections), "image_id": image_id})
    return pd.DataFrame(rows)
