import csv

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
from PIL import Image  # noqa: E402

from src.models.classifier import (  # noqa: E402
    CropDataset, build_convnext_tiny, class_weights, eval_transform, train_transform,
)
from src.models.signs_dataset import convert_label_text, parse_args as signs_args, run as signs_run, verify  # noqa: E402
from src.models.two_stage import TwoStagePredictor, crop_window  # noqa: E402

AUG = {"scale_min": 0.75, "ratio": [0.8, 1.25], "hflip": 0.5, "rotation_deg": 10,
       "brightness": 0.15, "contrast": 0.15, "saturation": 0.1}


# ----------------------------------------------------------------------- one-class dataset
def test_convert_label_text_only_changes_the_class_id():
    assert convert_label_text("1 0.5 0.5 0.2 0.4\n0 0.1 0.2 0.3 0.4\n") == "0 0.5 0.5 0.2 0.4\n0 0.1 0.2 0.3 0.4\n"


def make_yolo(root, n_per_split=2):
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (root / "yolo" / sub / split).mkdir(parents=True)
        for i in range(n_per_split):
            Image.new("RGB", (64, 48), (10 * i, 20, 30)).save(root / "yolo" / "images" / split / f"{split}{i}.jpg")
            (root / "yolo" / "labels" / split / f"{split}{i}.txt").write_text(
                f"{i % 2} 0.5 0.5 0.4 0.4\n{(i + 1) % 2} 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (root / "yolo" / "data.yaml").write_text("names:\n  0: a\n  1: b\n", encoding="utf-8")


def signs_config(tmp_path):
    config = {"paths": {"raw_dir": str(tmp_path / "raw"), "validated_dir": str(tmp_path / "validated"),
                        "reports_dir": str(tmp_path / "reports")},
              "processing": {"out_dir": str(tmp_path / "processed")},
              "signs_dataset": {"out_dir": str(tmp_path / "signs"), "class_name": "sign"}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_signs_dataset_is_the_same_pictures_with_one_class(tmp_path):
    make_yolo(tmp_path / "processed")
    assert signs_run(signs_args(["--config", str(signs_config(tmp_path))])) == 0
    out = tmp_path / "signs"
    assert (out / "images" / "val" / "val0.jpg").read_bytes() == (tmp_path / "processed" / "yolo" / "images" / "val" / "val0.jpg").read_bytes()
    assert (out / "labels" / "val" / "val1.txt").read_text(encoding="utf-8") == "0 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.1 0.1\n"
    assert "0: sign" in (out / "data.yaml").read_text(encoding="utf-8") and "path:" not in (out / "data.yaml").read_text(encoding="utf-8")


def test_signs_verify_catches_changed_images_and_boxes(tmp_path):
    make_yolo(tmp_path / "processed")
    signs_run(signs_args(["--config", str(signs_config(tmp_path))]))
    src, dst = tmp_path / "processed" / "yolo", tmp_path / "signs"
    assert verify(src, dst) == []
    (dst / "labels" / "train" / "train0.txt").write_text("0 0.9 0.5 0.4 0.4\n0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    Image.new("RGB", (64, 48), (255, 0, 0)).save(dst / "images" / "test" / "test0.jpg")
    problems = verify(src, dst)
    assert any("boxes differ" in p for p in problems) and any("image bytes differ" in p for p in problems)


def test_signs_refuses_to_delete_source_data(tmp_path):
    make_yolo(tmp_path / "processed")
    config = yaml.safe_load(signs_config(tmp_path).read_text(encoding="utf-8"))
    config["signs_dataset"]["out_dir"] = config["processing"]["out_dir"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert signs_run(signs_args(["--config", str(path)])) == 1
    assert (tmp_path / "processed" / "yolo" / "data.yaml").is_file()


# ----------------------------------------------------------------------- classifier pieces
def test_class_weights_favour_the_rarer_class():
    weights = class_weights([0] * 80 + [1] * 20, 2)
    assert weights[1] == pytest.approx(2.5) and weights[0] == pytest.approx(0.625)
    assert class_weights([0, 0], 2)[1] > 0                     # a missing class does not divide by zero


def make_crops(root):
    rows = []
    for split in ("train", "val"):
        for label in ("Reflective", "Non-Reflective"):
            folder = root / "crops" / split / label
            folder.mkdir(parents=True)
            for i in range(3):
                Image.new("RGB", (40 + i, 30), (100, 120, 140)).save(folder / f"{i}.jpg")
                rows.append({"file": f"{split}/{label}/{i}.jpg", "split": split, "label": label})
    with open(root / "crops.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "split", "label"])
        writer.writeheader()
        writer.writerows(rows)


def test_crop_dataset_reads_one_split_with_class_ids(tmp_path):
    make_crops(tmp_path)
    ds = CropDataset(tmp_path / "crops.csv", tmp_path / "crops", "val", eval_transform(32),
                     {"Reflective": 0, "Non-Reflective": 1})
    assert len(ds) == 6 and sorted(set(ds.labels)) == [0, 1]
    image, target = ds[0]
    assert tuple(image.shape) == (3, 32, 32) and target in (0, 1)


def test_train_transform_is_random_and_eval_transform_is_not():
    image = Image.effect_noise((60, 40), 40).convert("RGB")
    torch.manual_seed(0)
    a, b = train_transform(32, AUG)(image), train_transform(32, AUG)(image)
    assert tuple(a.shape) == (3, 32, 32) and not torch.equal(a, b)
    assert torch.equal(eval_transform(32)(image), eval_transform(32)(image))


def test_convnext_tiny_has_a_fresh_two_class_head():
    model = build_convnext_tiny(2, pretrained=False)
    assert tuple(model(torch.zeros(2, 3, 64, 64)).shape) == (2, 2)
    assert model.classifier[2].out_features == 2


# ----------------------------------------------------------------------- two-stage predictor
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 16 * 16, 2))

    def forward(self, x):
        return self.net(x)


def test_crop_window_grows_by_the_margin_and_stays_inside():
    assert crop_window((40, 40, 60, 60), 0.1, 100, 100) == (38, 38, 62, 62)
    assert crop_window((0, 0, 20, 20), 0.5, 100, 100) == (0, 0, 30, 30)


def test_predictor_classifies_crops_and_never_guesses_tiny_ones():
    image = Image.new("RGB", (200, 100), (120, 120, 120))
    detections = [(20, 20, 80, 80, 0.9), (150, 10, 158, 18, 0.5)]            # the second one is 8px: too small
    predictor = TwoStagePredictor(lambda im: detections, Tiny(), eval_transform(16),
                                  {0: "Reflective", 1: "Non-Reflective"}, margin=0.1, min_crop_side=24)
    first, second = predictor.predict(image)
    assert first["label"] in ("Reflective", "Non-Reflective") and sum(first["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert first["window"] == crop_window((20, 20, 80, 80), 0.1, 200, 100)
    assert second["too_small"] and second["label"] is None and second["probabilities"] is None


def test_predictor_handles_an_image_without_detections():
    predictor = TwoStagePredictor(lambda im: [], Tiny(), eval_transform(16), {0: "a", 1: "b"}, margin=0.1)
    assert predictor.predict(Image.new("RGB", (50, 50))) == []


def test_classifying_in_small_chunks_gives_the_same_answers_as_one_big_batch():
    image = Image.new("RGB", (300, 300), (120, 120, 120))
    for i in range(40):
        image.paste((i * 5 % 255, 40, 200), (i % 8 * 36, i // 8 * 50, i % 8 * 36 + 30, i // 8 * 50 + 40))
    detections = [(i % 8 * 36, i // 8 * 50, i % 8 * 36 + 30, i // 8 * 50 + 40, 0.5) for i in range(40)]
    torch.manual_seed(0)
    net = Tiny()
    names = {0: "a", 1: "b"}
    big = TwoStagePredictor(lambda im: detections, net, eval_transform(16), names, margin=0.1, min_crop_side=8, chunk=1000)
    small = TwoStagePredictor(lambda im: detections, net, eval_transform(16), names, margin=0.1, min_crop_side=8, chunk=7)
    a, b = big.predict(image), small.predict(image)
    assert len(a) == len(b) == 40 and all(x["probabilities"] == pytest.approx(y["probabilities"], abs=1e-6) for x, y in zip(a, b))
