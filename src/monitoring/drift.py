"""Has what the model sees (and says) in production moved away from what it was validated on?

Per feature: PSI (population stability index) and, for numbers, the Kolmogorov-Smirnov test; for yes/no features, a two-proportion z-test.
A feature drifts when the shift is both large enough to matter (PSI / difference) and unlikely to be chance (p-value).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index over quantile bins of the reference. 0 = same; above 0.2 = clearly different."""
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return math.nan
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                                   # constant reference: compare the share equal to that constant
        a, b = float(np.mean(reference == reference[0])), float(np.mean(current == reference[0]))
        edges = None
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        a = np.histogram(reference, edges)[0] / len(reference)
        b = np.histogram(current, edges)[0] / len(current)
    a, b = np.clip(np.atleast_1d(a), 1e-4, None), np.clip(np.atleast_1d(b), 1e-4, None)
    if edges is None:
        a, b = np.array([a[0], 1 - a[0]]).clip(1e-4), np.array([b[0], 1 - b[0]]).clip(1e-4)
    return float(np.sum((b - a) * np.log(b / a)))


def numeric_drift(ref: pd.Series, cur: pd.Series, cfg: dict) -> dict:
    r, c = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(r) < 5 or len(c) < 5:
        return {"test": "ks+psi", "status": "insufficient_data", "drifted": False, "n_reference": len(r), "n_current": len(c)}
    value = psi(r, c)
    p = float(stats.ks_2samp(r, c).pvalue)
    level = "alert" if value >= cfg["psi_alert"] and p < cfg["alpha"] else "warn" if value >= cfg["psi_warn"] and p < cfg["alpha"] else "ok"
    return {"test": "ks+psi", "psi": round(value, 4), "p_value": round(p, 6), "reference_mean": round(float(r.mean()), 4),
            "current_mean": round(float(c.mean()), 4), "status": level, "drifted": level == "alert", "n_reference": len(r), "n_current": len(c)}


def binary_drift(ref: pd.Series, cur: pd.Series, cfg: dict) -> dict:
    r, c = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(r) < 5 or len(c) < 5:
        return {"test": "proportion", "status": "insufficient_data", "drifted": False, "n_reference": len(r), "n_current": len(c)}
    p1, p2 = float(r.mean()), float(c.mean())
    pooled = (r.sum() + c.sum()) / (len(r) + len(c))
    se = math.sqrt(pooled * (1 - pooled) * (1 / len(r) + 1 / len(c)))
    p = 1.0 if se == 0 else float(2 * (1 - stats.norm.cdf(abs(p2 - p1) / se)))
    drifted = p < cfg["alpha"] and abs(p2 - p1) >= cfg["min_binary_difference"]
    return {"test": "proportion", "p_value": round(p, 6), "reference_mean": round(p1, 4), "current_mean": round(p2, 4),
            "status": "alert" if drifted else "ok", "drifted": drifted, "n_reference": len(r), "n_current": len(c)}


def service_health(current: pd.DataFrame, reference: pd.DataFrame, cfg: dict) -> dict:
    """Speed and the share of pictures without a sign (a sudden rise means the model stopped seeing signs)."""
    out = {}
    seconds = current["seconds"].dropna()
    if len(seconds):
        p95 = float(np.quantile(seconds, 0.95))
        out["p95_seconds"] = {"value": round(p95, 3), "limit": cfg["p95_seconds_max"], "status": "warn" if p95 > cfg["p95_seconds_max"] else "ok"}
    rise = float(current["empty"].mean() - reference["empty"].mean())
    out["empty_share_increase"] = {"value": round(rise, 4), "limit": cfg["empty_share_max_increase"], "status": "warn" if rise > cfg["empty_share_max_increase"] else "ok"}
    return out


def detect(reference: pd.DataFrame, current: pd.DataFrame, mcfg: dict) -> dict:
    """The full verdict. status: ok | warn | alert | insufficient_data."""
    window = {"n_reference": len(reference), "n_current": len(current)}
    if len(current) < mcfg["logs"]["min_records"]:
        return {"status": "insufficient_data", "reason": f"{len(current)} pictures in the window, at least {mcfg['logs']['min_records']} are needed",
                "features": {}, "drifted": [], "share_drifted": 0.0, "service": {}, **window}
    dcfg, features = mcfg["drift"], {}
    for name, kind in dcfg["features"].items():
        features[name] = (binary_drift if kind == "binary" else numeric_drift)(reference[name], current[name], dcfg)
    judged = [f for f in features.values() if f["status"] != "insufficient_data"]
    drifted = [n for n, f in features.items() if f["drifted"]]
    share = len(drifted) / len(judged) if judged else 0.0
    service = service_health(current, reference, mcfg["service"])
    status = ("alert" if drifted else "warn" if any(f["status"] == "warn" for f in features.values()) or any(s["status"] == "warn" for s in service.values()) else "ok")
    return {"status": status, "features": features, "drifted": drifted, "share_drifted": round(share, 3), "service": service, **window}
