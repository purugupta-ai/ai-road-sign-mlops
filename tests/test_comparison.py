import json
from pathlib import Path

import pytest
import torch
import torchvision
from PIL import Image

from src.evaluation import compare, legacy, predictions
from src.evaluation.predictions import ModelSpec, ensure_predictions

POS = "Non-Reflective"
LABELS = ["Reflective", POS]


def box(x, size=20):
    return (x, 0, x + size, size)


# ----------------------------------------------------------------------- thresholds and counts
def two_images():
    return {
        "a": {"gt": [(box(0), POS), (box(100), POS)],
              "pred": [(box(0), 0.9, POS), (box(100), 0.4, POS), (box(200), 0.3, POS)]},     # one false alarm at 0.3
        "b": {"gt": [(box(0), POS)], "pred": [(box(0), 0.6, POS), (box(150), 0.2, POS)]},    # a false alarm at 0.2
    }


def test_image_counts_apply_the_confidence_threshold():
    img = two_images()["a"]
    assert compare.image_counts(img, POS, 0.5, 0.25) == (2, 3, 2)
    assert compare.image_counts(img, POS, 0.5, 0.5) == (2, 1, 1)
    assert compare.image_counts(img, POS, 0.5, 0.95) == (2, 0, 0)


def test_the_chosen_threshold_has_the_best_f1_and_ties_go_to_the_default():
    chosen = compare.choose_threshold(two_images(), POS, 0.5, default=0.25)
    assert chosen["conf"] == pytest.approx(0.35, abs=0.1) and chosen["f1"] > 0.85          # drops the 0.3 and 0.2 false alarms, keeps 0.4
    flat = {"a": {"gt": [(box(0), POS)], "pred": [(box(0), 0.99, POS)]}}
    assert compare.choose_threshold(flat, POS, 0.5, default=0.25)["conf"] == 0.25


# ----------------------------------------------------------------------- size groups
def test_size_groups_come_from_the_training_labels(tmp_path):
    for i, area in enumerate([0.001, 0.002, 0.01, 0.02, 0.1, 0.2]):
        (tmp_path / f"{i}.txt").write_text(f"1 0.5 0.5 {area ** 0.5} {area ** 0.5}\n", encoding="utf-8")
    edges = compare.size_edges(tmp_path)
    assert edges == pytest.approx([0.01, 0.1], rel=1e-6)
    assert compare.size_group((0, 0, 10, 10), (1000, 1000), edges) == "small"
    assert compare.size_group((0, 0, 150, 150), (1000, 1000), edges) == "medium"
    assert compare.size_group((0, 0, 500, 500), (1000, 1000), edges) == "large"


def test_by_size_reports_found_class_and_positive_recall_per_group():
    images = {"a": {"gt": [(box(0, 10), POS), (box(100, 300), "Reflective"), (box(500, 300), POS)],
                    "pred": [(box(0, 10), 0.9, POS), (box(100, 300), 0.9, POS)]}}      # right sign wrong class; third sign missed
    sizes = {"a": (1000, 1000)}
    table = compare.by_size(images, sizes, [0.001, 0.05], POS, 0.5, 0.25)
    assert table["small"]["found_rate"] == 1.0 and table["small"]["positive_recall"] == 1.0
    assert table.get("medium", {}).get("objects", 0) == 0
    assert table["large"]["objects"] == 2 and table["large"]["found"] == 1 and table["large"]["class_right_when_found"] == 0.0
    assert table["large"]["positive_objects"] == 1 and table["large"]["positive_recall"] == 0.0


# ----------------------------------------------------------------------- bootstrap
def test_bootstrap_interval_excludes_zero_for_a_clear_gap_and_includes_it_for_a_tie():
    good = [[(1, 1, 1)] * 60 + [(1, 1, 0)] * 10 for _ in range(3)]          # recall about 0.86
    bad = [[(1, 1, 1)] * 35 + [(1, 1, 0)] * 35 for _ in range(3)]           # recall 0.5
    gap = compare.bootstrap_difference(good, bad, n=300)
    assert gap["recall"]["low"] > 0.15 and gap["recall"]["a_better_in"] == 1.0
    tie = compare.bootstrap_difference(good, good, n=300)
    assert tie["recall"]["low"] <= 0 <= tie["recall"]["high"]


def test_mean_std_ignores_missing_values():
    assert compare.mean_std([0.5, None, 0.7]) == {"mean": 0.6, "std": 0.1414}
    assert compare.mean_std([None]) == {"mean": None, "std": None}


# ----------------------------------------------------------------------- the test split is scored once
@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(predictions, "PREDICTIONS_DIR", str(tmp_path / "preds"))
    monkeypatch.setattr(predictions, "LEDGER", str(tmp_path / "ledger.json"))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights-1")
    image = tmp_path / "i.jpg"
    Image.new("RGB", (40, 30)).save(image)
    items = {"i": {"path": image, "gt": [(box(0), POS)]}}
    calls = []

    def factory(spec):
        def run(items_, log):
            calls.append(spec.model_id)
            return {i: [(box(0), 0.9, POS)] for i in items_}, 2
        return run
    return SimpleNamespace_(weights=weights, items=items, factory=factory, calls=calls)


class SimpleNamespace_:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_test_split_needs_the_flag_and_is_scored_once_per_weights(store):
    spec = ModelSpec("m", "arch1", {"detector": str(store.weights)})
    quiet = lambda *a, **k: None                                                    # noqa: E731
    with pytest.raises(PermissionError, match="--allow-test"):
        ensure_predictions(spec, "test", store.items, store.factory, log=quiet)
    first = ensure_predictions(spec, "test", store.items, store.factory, allow_test=True, log=quiet)
    assert first["unclassified"] == 2 and first["images"]["i"]["size"] == [40, 30] and store.calls == ["m"]
    ensure_predictions(spec, "test", store.items, store.factory, allow_test=True, log=quiet)       # served from the saved file
    assert store.calls == ["m"]
    predictions.cache_path("m", "test").unlink()                                    # saved predictions lost: scoring again is refused
    with pytest.raises(PermissionError, match="already scored"):
        ensure_predictions(spec, "test", store.items, store.factory, allow_test=True, log=quiet)
    ensure_predictions(spec, "test", store.items, store.factory, allow_test=True, force=True, log=quiet)
    assert store.calls == ["m", "m"]


def test_changed_weights_or_options_are_a_new_model_for_the_cache(store):
    quiet = lambda *a, **k: None                                                    # noqa: E731
    spec = ModelSpec("m", "legacy_single", {"detector": str(store.weights)}, {"class_map": {0: "Reflective"}})
    ensure_predictions(spec, "val", store.items, store.factory, log=quiet)
    ensure_predictions(spec, "val", store.items, store.factory, log=quiet)
    assert store.calls == ["m"]
    changed = ModelSpec("m", "legacy_single", {"detector": str(store.weights)}, {"class_map": {0: "Non-Reflective"}})
    ensure_predictions(changed, "val", store.items, store.factory, log=quiet)
    assert store.calls == ["m", "m"]
    store.weights.write_bytes(b"weights-2")
    ensure_predictions(spec, "val", store.items, store.factory, log=quiet)
    assert store.calls == ["m", "m", "m"]


# ----------------------------------------------------------------------- the whole comparison on synthetic predictions
def test_comparison_pipeline_on_synthetic_models(store, tmp_path):
    quiet = lambda *a, **k: None                                                    # noqa: E731
    images = {}
    for n in range(6):
        path = tmp_path / f"s{n}.jpg"
        Image.new("RGB", (200, 100)).save(path)
        images[f"s{n}"] = {"path": path, "gt": [(box(10, 40), POS if n % 2 == 0 else "Reflective")]}

    def make_factory(good: bool):
        def factory(spec):
            def run(items, log):
                out = {}
                for i, (image_id, item) in enumerate(items.items()):
                    truth = item["gt"][0][1]
                    flipped = "Reflective" if truth == POS else POS
                    label = truth if (good or i % 3) else flipped
                    out[image_id] = [(item["gt"][0][0], 0.8, label)]
                return out, 0
            return run
        return factory
    weights = []
    for name in ("a", "b"):
        w = tmp_path / f"{name}.pt"
        w.write_bytes(name.encode())
        weights.append(str(w))
    groups = {"1": [ModelSpec(f"one{s}", "arch1", {"detector": weights[0]}, {"s": s}) for s in (1, 2)],
              "2": [ModelSpec(f"two{s}", "arch1", {"detector": weights[1]}, {"s": s}) for s in (1, 2)]}

    def factory(spec):
        return make_factory(spec.model_id.startswith("one"))(spec)
    ctx = {"positive": POS, "labels": LABELS, "iou": 0.5, "default_conf": 0.25, "edges": [0.001, 0.05],
           "family": {i: "fam" for i in images}, "factory": factory}
    val = compare.score_split(groups, "val", images, ctx, None, False, False, quiet)
    thresholds = {m: s["threshold"] for m, s in val.items()}
    test = compare.score_split(groups, "test", images, ctx, thresholds, True, False, quiet)
    summary = compare.summarise_groups(test)
    assert summary["1"]["recall"]["mean"] == 1.0 and summary["2"]["recall"]["mean"] < 1.0
    boot = compare.pairwise(test, "1", "2", 200)
    assert boot["recall"]["difference"] > 0
    report = {"generated_utc": "t", "git_commit": "c", "git_dirty": False, "tag": "x", "seeds": [1, 2], "positive_class": POS,
              "size_edges": [0.001, 0.05], "val": {"summary": compare.summarise_groups(val), "scores": {}, "bootstrap": {}},
              "test": {"summary": summary, "scores": {}, "bootstrap": boot}}
    text = compare.report_markdown(report)
    assert "Test split (the headline result)" in text and "paired bootstrap" in text and "Fairness and limits" in text
    assert "by object size" in text.lower() and "by source family" in text.lower()


# ----------------------------------------------------------------------- legacy adapters
def test_class_names_of_old_models_are_matched_or_the_person_is_told_what_to_pass():
    names = {0: "Reflective", 1: "non_reflective"}
    assert legacy.class_mapping(names, None, {0: "Reflective", 1: POS}) == {0: "Reflective", 1: POS}
    with pytest.raises(ValueError, match="legacy-class-map"):
        legacy.class_mapping({0: "sign"}, None, {0: "Reflective", 1: POS})
    assert legacy.class_mapping({0: "sign"}, {0: "Reflective"}, {0: "Reflective", 1: POS}) == {0: "Reflective"}
    assert legacy.parse_class_map("0=Reflective, 1=Non-Reflective") == {0: "Reflective", 1: "Non-Reflective"}


def test_old_classifier_files_load_as_a_plain_state_dict_a_wrapped_one_or_a_whole_model(tmp_path):
    model = torchvision.models.convnext_tiny(weights=None, num_classes=2)
    plain, wrapped, whole = tmp_path / "p.pt", tmp_path / "w.pt", tmp_path / "m.pt"
    torch.save(model.state_dict(), plain)
    torch.save({"model_state_dict": {f"module.{k}": v for k, v in model.state_dict().items()}, "epoch": 3}, wrapped)
    torch.save(model, whole)
    for path in (plain, wrapped, whole):
        loaded = legacy.load_classifier(str(path))
        assert loaded(torch.zeros(1, 3, 64, 64)).shape == (1, 2)
    torch.save({"weights": torch.zeros(3)}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="no ConvNeXt"):
        legacy.load_classifier(str(tmp_path / "bad.pt"))


def test_legacy_models_are_only_added_when_given():
    import argparse
    parser = argparse.ArgumentParser()
    legacy.add_arguments(parser)
    assert legacy.specs_from_args(parser.parse_args([])) == []
    specs = legacy.specs_from_args(parser.parse_args(["--legacy-single", "a.pt", "--legacy-stage1", "b.pt", "--legacy-stage2", "c.pt"]))
    assert [s.model_id for s in specs] == ["legacy_single", "legacy_two_stage"]
    with pytest.raises(SystemExit):
        legacy.specs_from_args(parser.parse_args(["--legacy-stage1", "b.pt"]))


def test_a_timm_style_classifier_file_is_renamed_and_gives_the_same_answers(tmp_path):
    timm = pytest.importorskip("timm")
    source = timm.create_model("convnext_tiny", pretrained=False, num_classes=2).eval()
    for p in source.parameters():                                                   # make layer scale and norms non-trivial
        torch.nn.init.normal_(p, 0, 0.05) if p.ndim == 1 else None
    path = tmp_path / "timm.pt"
    torch.save({"model": source.state_dict(), "classes": ["Non-Reflective", "Reflective"], "epoch": 2, "img_size": 224}, path)
    loaded = legacy.load_classifier(str(path))
    batch = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(source(batch), loaded(batch), atol=1e-4)


def test_the_old_classifier_keeps_its_own_class_order(tmp_path):
    model = torchvision.models.convnext_tiny(weights=None, num_classes=2)
    path = tmp_path / "c.pt"
    torch.save({"model": model.state_dict(), "classes": ["Non-Reflective", "Reflective"]}, path)
    assert legacy.checkpoint_classes(str(path)) == ["Non-Reflective", "Reflective"]
    own = dict(enumerate(legacy.checkpoint_classes(str(path))))
    assert legacy.class_mapping(own, None, {0: "Reflective", 1: POS}) == {0: POS, 1: "Reflective"}
    torch.save(model.state_dict(), tmp_path / "plain.pt")
    assert legacy.checkpoint_classes(str(tmp_path / "plain.pt")) is None
