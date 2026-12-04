"""Metrics shared by the baselines and by both architectures.

Everything here is plain Python (no torch), so the same numbers are produced for every model.

Object-level matching follows the usual detection rule: a prediction is a true positive when its
IoU with a not-yet-matched ground-truth box is at least `iou_threshold` (and, for the per-class
numbers, the class is the same). Predictions are taken in order of confidence.

Three views of the same predictions are reported, because they answer different questions:
  * per class      - the headline numbers (recall / precision / AP for each class)
  * class-agnostic - did the detector find the sign at all, whatever it called it?
  * classification - of the signs that were found, how often was the class right?
"""
from __future__ import annotations

import math
from collections import defaultdict


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95 percent Wilson interval for a proportion k / n. (None, None) when n is 0."""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def ratio(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def classification_report(y_true: list, y_pred: list, labels: list[str], positive: str) -> dict:
    """Confusion matrix, per-class recall, and recall / precision of the positive class with intervals."""
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    n = len(y_true)
    correct = sum(matrix[c][c] for c in labels)
    recalls = {c: ratio(matrix[c][c], sum(matrix[c].values())) for c in labels}
    present = [v for v in recalls.values() if v is not None]
    tp = matrix[positive][positive]
    n_pos = sum(matrix[positive].values())
    n_pred_pos = sum(matrix[t][positive] for t in labels)
    precision, recall = ratio(tp, n_pred_pos), ratio(tp, n_pos)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0 if n_pos else None
    return {"n": n, "accuracy": ratio(correct, n),
            "balanced_accuracy": round(sum(present) / len(present), 4) if present else None,
            "recall_per_class": recalls, "confusion": matrix,
            "positive": {"class": positive, "objects": n_pos, "predicted": n_pred_pos,
                         "recall": recall, "recall_ci": wilson_interval(tp, n_pos),
                         "precision": precision, "precision_ci": wilson_interval(tp, n_pred_pos), "f1": f1}}


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gts: list, preds: list, iou_threshold: float, same_class: bool) -> list:
    """Greedy matching. gts = [(box, class)], preds = [(box, conf, class)].

    Returns one entry per prediction, in the order of decreasing confidence:
    (confidence, gt_index or None, predicted class, ground-truth class or None).
    """
    taken: set[int] = set()
    result = []
    for box, conf, cls in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = None, iou_threshold
        for index, (gbox, gcls) in enumerate(gts):
            if index in taken or (same_class and gcls != cls):
                continue
            value = iou(box, gbox)
            if value >= best_iou:
                best, best_iou = index, value
        if best is not None:
            taken.add(best)
        result.append((conf, best, cls, gts[best][1] if best is not None else None))
    return result


def average_precision(scores_and_flags: list[tuple[float, bool]], n_gt: int) -> float | None:
    """Area under the precision-recall curve (all-point interpolation). None without ground truth."""
    if n_gt == 0:
        return None
    ordered = sorted(scores_and_flags, key=lambda x: -x[0])
    tp = fp = 0
    points = []
    for _, flag in ordered:
        tp, fp = tp + flag, fp + (not flag)
        points.append((tp / n_gt, tp / (tp + fp)))
    ap, previous_recall = 0.0, 0.0
    for index, (recall, _) in enumerate(points):
        precision = max(p for _, p in points[index:])
        ap += (recall - previous_recall) * precision
        previous_recall = recall
    return round(ap, 4)


def evaluate_detections(images: dict, labels: list[str], positive: str, iou_threshold: float = 0.5,
                        conf_threshold: float = 0.25) -> dict:
    """images = {image_id: {"gt": [(box, class)], "pred": [(box, conf, class)]}}.

    Precision and recall use predictions with confidence >= conf_threshold. AP uses all predictions.
    """
    per_class = {}
    for cls in labels:
        flags, tp = [], 0
        n_gt, n_pred = 0, 0
        for item in images.values():
            gts = [g for g in item["gt"] if g[1] == cls]
            preds = [p for p in item["pred"] if p[2] == cls]
            n_gt += len(gts)
            matched = match(gts, preds, iou_threshold, same_class=False)
            flags += [(conf, index is not None) for conf, index, _, _ in matched]
            kept = [m for m in matched if m[0] >= conf_threshold]
            n_pred += len(kept)
            tp += sum(1 for m in kept if m[1] is not None)
        per_class[cls] = {"objects": n_gt, "predicted": n_pred, "tp": tp,
                          "recall": ratio(tp, n_gt), "recall_ci": wilson_interval(tp, n_gt),
                          "precision": ratio(tp, n_pred), "precision_ci": wilson_interval(tp, n_pred),
                          "ap50": average_precision(flags, n_gt)}

    flags, tp, n_gt, n_pred, found, right = [], 0, 0, 0, 0, 0
    for item in images.values():
        n_gt += len(item["gt"])
        matched = match(item["gt"], item["pred"], iou_threshold, same_class=False)
        flags += [(conf, index is not None) for conf, index, _, _ in matched]
        kept = [m for m in matched if m[0] >= conf_threshold]
        n_pred += len(kept)
        tp += sum(1 for m in kept if m[1] is not None)
        found += sum(1 for m in kept if m[1] is not None)
        right += sum(1 for m in kept if m[1] is not None and m[2] == m[3])
    agnostic = {"objects": n_gt, "predicted": n_pred, "tp": tp, "recall": ratio(tp, n_gt),
                "recall_ci": wilson_interval(tp, n_gt), "precision": ratio(tp, n_pred),
                "precision_ci": wilson_interval(tp, n_pred), "ap50": average_precision(flags, n_gt)}
    classes_ap = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    return {"iou_threshold": iou_threshold, "conf_threshold": conf_threshold, "per_class": per_class,
            "class_agnostic": agnostic,
            "classification_of_found": {"found": found, "correct": right, "accuracy": ratio(right, found),
                                        "accuracy_ci": wilson_interval(right, found)},
            "map50": round(sum(classes_ap) / len(classes_ap), 4) if classes_ap else None,
            "positive": per_class[positive]}


def evaluate_by_group(images: dict, groups: dict, labels: list[str], positive: str, iou_threshold: float = 0.5,
                      conf_threshold: float = 0.25) -> dict:
    """Positive-class numbers per group (for example per source family). groups = {image_id: group}."""
    members = defaultdict(dict)
    for image_id, item in images.items():
        members[groups.get(image_id, "unknown")][image_id] = item
    return {g: evaluate_detections(sub, labels, positive, iou_threshold, conf_threshold)["positive"]
            for g, sub in sorted(members.items())}
