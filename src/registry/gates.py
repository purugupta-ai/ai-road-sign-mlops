"""Quality gates and the promotion decision. Pure functions: no MLflow, no files, so every rule can be tested.

Gates are measured on the VALIDATION split (mean over seeds). The test split is used only as a confirmation
(the model must not collapse on it) and never to choose between models.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.validation.common import resolve

ALIASES = ("production", "challenger", "pending-approval", "reference")


def load_registry_config(path: str = "configs/registry_config.yaml") -> dict:
    return yaml.safe_load(resolve(path).read_text(encoding="utf-8"))


def f1_of(tp: int, n_gt: int, n_pred: int) -> float:
    recall, precision = tp / n_gt if n_gt else 0.0, tp / n_pred if n_pred else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def gate(name: str, ok: bool, value, limit, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "value": value, "limit": limit, "detail": detail}


def evaluate_gates(summary: dict, test_summary: dict | None, models_found: int, models_expected: int,
                   provenance_ok: bool, cfg: dict) -> list[dict]:
    """summary / test_summary: the mean_std dicts of one architecture from the comparison report."""
    g = cfg["gates"]
    recall, precision, f1 = (summary[k]["mean"] for k in ("recall", "precision", "f1"))
    results = [
        gate("all seeds trained and evaluated", models_found == models_expected, models_found, models_expected),
        gate("evaluated weights are the registered weights", provenance_ok, provenance_ok, True,
             "the saved predictions carry the checksum of the weights that will be registered"),
        gate("validation recall", recall is not None and recall >= g["min_recall"], recall, g["min_recall"]),
        gate("validation precision", precision is not None and precision >= g["min_precision"], precision, g["min_precision"]),
        gate("validation F1", f1 is not None and f1 >= g["min_f1"], f1, g["min_f1"]),
        gate("seeds agree (recall std)", summary["recall"]["std"] is not None and summary["recall"]["std"] <= g["max_recall_std"],
             summary["recall"]["std"], g["max_recall_std"]),
    ]
    if test_summary is not None and test_summary["recall"]["mean"] is not None:
        drop = round(recall - test_summary["recall"]["mean"], 4)
        results.append(gate("test recall confirms validation", drop <= g["max_test_drop"], drop, g["max_test_drop"],
                            "validation recall minus test recall"))
    else:
        results.append(gate("test recall confirms validation", not g.get("require_test", False), None, g["max_test_drop"],
                            "test split not scored yet" + (" (required)" if g.get("require_test") else " (not required)")))
    return results


def passed(results: list[dict]) -> bool:
    return all(r["ok"] for r in results)


def best_seed(per_seed: dict[str, dict]) -> str:
    """Model id with the best validation F1 (ties: the smaller id, so the choice is stable)."""
    def key(item):
        model_id, score = item
        p = score["metrics"]["positive"]
        return (-round(f1_of(p["tp"], p["objects"], p["predicted"]), 6), model_id)
    return sorted(per_seed.items(), key=key)[0][0]


def decide(candidates: dict[str, dict], current: dict | None, boot_f1: dict | None, cfg: dict, approve: bool) -> dict:
    """candidates: architecture key -> {"passed": bool, "f1": validation F1 mean}. current: {"arch", "f1"} or None.

    Returns {"register": [...], "production": arch or None, "challenger": [...], "pending": arch or None, "reasons": [...]}."""
    promo = cfg["promotion"]
    ok = {a: c for a, c in candidates.items() if c["passed"]}
    out = {"register": sorted(ok), "production": None, "challenger": [], "pending": None, "reasons": []}
    if not ok:
        out["reasons"].append("no architecture passed the quality gates, so nothing is registered")
        return out
    leader = max(ok, key=lambda a: (ok[a]["f1"], a))
    if len(ok) == 2 and boot_f1 and boot_f1.get("low") is not None and boot_f1["low"] <= 0 <= boot_f1["high"]:
        leader = promo["tie_prefers"] if promo["tie_prefers"] in ok else leader
        out["reasons"].append("the paired bootstrap cannot tell the architectures apart on validation F1, "
                              f"so the preferred simpler one ({promo['tie_prefers']}) leads")
    else:
        out["reasons"].append(f"{leader} leads on validation F1")
    if current is None:
        if promo.get("auto_first", True) or approve:
            out["production"] = leader
            out["reasons"].append("no production model exists yet: the leader becomes production")
        else:
            out["pending"] = leader
            out["reasons"].append("no production model yet and auto_first is off: waiting for approval")
    else:
        gain = ok[leader]["f1"] - current["f1"]
        if gain >= promo["margin"]:
            if approve:
                out["production"] = leader
                out["reasons"].append(f"validation F1 beats the current production model by {gain:.3f} (needed {promo['margin']}) and the change is approved")
            else:
                out["pending"] = leader
                out["reasons"].append(f"validation F1 beats the current production model by {gain:.3f}: waiting for approval (--approve)")
        else:
            out["reasons"].append(f"the leader does not beat the current production model by the required {promo['margin']} "
                                  f"(difference {gain:.3f}): production stays")
    out["challenger"] = [a for a in ok if a != out["production"] and a != out["pending"]]
    return out
