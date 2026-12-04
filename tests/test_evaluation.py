import csv
import json

import pytest

from src.evaluation.baselines import BASELINES, fit_and_score
from src.evaluation.metrics import (
    average_precision, classification_report, evaluate_by_group, evaluate_detections, iou, match, wilson_interval,
)

LABELS = ["Reflective", "Non-Reflective"]
POS = "Non-Reflective"


# ----------------------------------------------------------------------- intervals and classification
def test_wilson_interval_is_wide_for_small_samples_and_empty_without_data():
    lo, hi = wilson_interval(8, 10)
    assert lo < 0.8 < hi and hi - lo > 0.3
    lo, hi = wilson_interval(800, 1000)
    assert hi - lo < 0.06
    assert wilson_interval(0, 0) == (None, None)
    assert wilson_interval(10, 10)[1] == 1.0


def test_classification_report_counts_recall_and_precision_of_the_positive_class():
    truth = ["Non-Reflective"] * 4 + ["Reflective"] * 6
    predicted = ["Non-Reflective", "Non-Reflective", "Non-Reflective", "Reflective"] + ["Non-Reflective"] + ["Reflective"] * 5
    r = classification_report(truth, predicted, LABELS, POS)
    assert r["positive"]["recall"] == 0.75 and r["positive"]["precision"] == 0.75
    assert r["accuracy"] == 0.8 and r["balanced_accuracy"] == pytest.approx((0.75 + 5 / 6) / 2, abs=1e-3)
    assert r["confusion"]["Non-Reflective"]["Reflective"] == 1


def test_classification_report_handles_a_class_that_is_never_predicted():
    r = classification_report(["Non-Reflective"] * 3, ["Reflective"] * 3, LABELS, POS)
    assert r["positive"]["recall"] == 0.0 and r["positive"]["precision"] is None and r["positive"]["f1"] == 0.0


# ----------------------------------------------------------------------- matching and AP
def test_iou_and_greedy_matching_use_each_true_box_once():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    gts = [((0, 0, 10, 10), "a")]
    preds = [((0, 0, 10, 10), 0.9, "a"), ((1, 1, 10, 10), 0.8, "a")]       # second one is a duplicate detection
    flags = [m[1] is not None for m in match(gts, preds, 0.5, same_class=True)]
    assert flags == [True, False]


def test_average_precision():
    assert average_precision([(0.9, True), (0.8, True)], 2) == 1.0
    assert average_precision([(0.9, False), (0.8, True)], 1) == 0.5            # a wrong first guess halves precision
    assert average_precision([], 3) == 0.0 and average_precision([(0.9, True)], 0) is None


def make_images():
    box = lambda x: (x, 0, x + 10, 10)                                          # noqa: E731
    return {
        "i1": {"gt": [(box(0), POS), (box(50), "Reflective")],
               "pred": [(box(0), 0.9, POS), (box(50), 0.8, "Reflective")]},                     # both right
        "i2": {"gt": [(box(0), POS)],
               "pred": [(box(0), 0.7, "Reflective"), (box(80), 0.6, POS)]},                      # found, wrong class; plus a false alarm
        "i3": {"gt": [(box(0), POS)], "pred": []},                                              # missed
    }


def test_evaluate_detections_separates_missed_signs_wrong_classes_and_false_alarms():
    m = evaluate_detections(make_images(), LABELS, POS, 0.5, 0.25)
    pos = m["positive"]
    assert pos["objects"] == 3 and pos["tp"] == 1 and pos["recall"] == pytest.approx(1 / 3, abs=1e-3)
    assert pos["predicted"] == 2 and pos["precision"] == 0.5
    assert m["class_agnostic"]["objects"] == 4 and m["class_agnostic"]["tp"] == 3          # three of four signs were found
    assert m["classification_of_found"] == {"found": 3, "correct": 2, "accuracy": pytest.approx(0.6667, abs=1e-3),
                                            "accuracy_ci": m["classification_of_found"]["accuracy_ci"]}


def test_confidence_threshold_changes_precision_and_recall_but_not_ap():
    low = evaluate_detections(make_images(), LABELS, POS, 0.5, 0.05)
    high = evaluate_detections(make_images(), LABELS, POS, 0.5, 0.95)
    assert low["positive"]["ap50"] == high["positive"]["ap50"]
    assert high["positive"]["predicted"] == 0 and high["positive"]["recall"] == 0.0 and high["positive"]["precision"] is None


def test_metrics_by_group():
    result = evaluate_by_group(make_images(), {"i1": "x", "i2": "y", "i3": "y"}, LABELS, POS)
    assert result["x"]["recall"] == 1.0 and result["y"]["recall"] == 0.0 and result["y"]["objects"] == 2


# ----------------------------------------------------------------------- baselines
def rows(split, family, area, label, n):
    return [{"split": split, "family": family, "area": area, "label": label} for _ in range(n)]


def test_baselines_are_fitted_on_train_only_and_unseen_cells_fall_back_to_the_majority():
    data = (rows("train", "a", "small", "Non-Reflective", 8) + rows("train", "a", "small", "Reflective", 2)
            + rows("train", "b", "big", "Reflective", 10)
            + rows("val", "a", "small", "Non-Reflective", 4) + rows("val", "b", "big", "Reflective", 4)
            + rows("val", "c", "small", "Non-Reflective", 2))                    # family c was never seen in train
    scores = fit_and_score(data, LABELS, POS)
    assert set(scores) == set(BASELINES)
    family = scores["source family"]["val"]
    assert family["positive"]["recall"] == pytest.approx(4 / 6, abs=1e-3)       # c falls back to the train majority (Reflective)
    assert scores["majority class"]["val"]["positive"]["recall"] == 0.0         # train majority is Reflective
    assert scores["source family"]["train"]["accuracy"] > scores["majority class"]["train"]["accuracy"]
