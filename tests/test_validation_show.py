from PIL import Image

from test_validation_overlays import _build_fake_project   # reuses the tiny synthetic project
from src.validation.show import parse_args, run


def test_show_writes_one_large_picture_per_match_and_reports_missing_names(tmp_path):
    config_path = _build_fake_project(tmp_path)
    args = parse_args(["--names", "a.png", "missing.png", "--config", str(config_path),
                       "--width", "300", "--height", "200", "--no-open"])
    assert run(args) == 0
    picture = tmp_path / "overlays" / "review" / "id1.jpg"
    assert picture.is_file()
    assert Image.open(picture).size[0] == 300


def test_show_returns_failure_when_nothing_matches(tmp_path):
    config_path = _build_fake_project(tmp_path)
    args = parse_args(["--names", "nothing.png", "--config", str(config_path), "--no-open"])
    assert run(args) == 1