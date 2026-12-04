import pytest
from PIL import Image

from src.validation.letterbox import load_gray_thumb, measure_bars


def grey_with_bars(size, bars, value=128):
    """bars = (left, right, top, bottom) in pixels, painted black."""
    image = Image.new("L", size, value)
    left, right, top, bottom = bars
    w, h = size
    for box in ((0, 0, left, h), (w - right, 0, w, h), (0, 0, w, top), (0, h - bottom, w, h)):
        if box[2] > box[0] and box[3] > box[1]:
            image.paste(0, box)
    return image


def test_pillarbox_is_detected_with_correct_fractions():
    m = measure_bars(grey_with_bars((200, 100), (30, 30, 0, 0)), 12, 0.03)
    assert m["letterboxed"] is True and m["kind"] == "pillarbox"
    assert m["left"] == pytest.approx(0.15) and m["right"] == pytest.approx(0.15)
    assert m["pad_fraction"] == pytest.approx(0.30)


def test_letterbox_top_and_bottom():
    m = measure_bars(grey_with_bars((100, 200), (0, 0, 30, 30)), 12, 0.03)
    assert m["kind"] == "letterbox" and m["pad_fraction"] == pytest.approx(0.30)


def test_bars_on_all_sides():
    # 20 px of 200 is 10 percent per side, so the content keeps 80 percent of each dimension
    m = measure_bars(grey_with_bars((200, 200), (20, 20, 20, 20)), 12, 0.03)
    assert m["kind"] == "both" and m["pad_fraction"] == pytest.approx(1 - 0.8 * 0.8)


def test_plain_image_has_no_bars():
    m = measure_bars(Image.new("L", (100, 100), 90), 12, 0.03)
    assert m["letterboxed"] is False and m["kind"] == "none" and m["pad_fraction"] == 0.0


def test_very_thin_padding_is_below_the_threshold():
    m = measure_bars(grey_with_bars((200, 100), (2, 0, 0, 0)), 12, 0.03)     # 1 percent only
    assert m["letterboxed"] is False and m["pad_fraction"] == pytest.approx(0.01)


def test_entirely_dark_image_is_reported_not_flagged():
    m = measure_bars(Image.new("L", (80, 80), 0), 12, 0.03)
    assert m["all_dark"] is True and m["letterboxed"] is False


def test_dark_scene_with_detail_in_every_row_and_column_is_not_flagged():
    image = Image.new("L", (100, 100), 5)
    for i in range(100):
        image.putpixel((i, i), 200)          # a bright diagonal touches every row and column
    assert measure_bars(image, 12, 0.03)["letterboxed"] is False


def test_thumbnail_is_made_upright_before_measuring(tmp_path):
    # stored sideways (96 x 192) with black columns left and right, EXIF orientation 6:
    # upright, the picture is 192 x 96 and the black parts are TOP and BOTTOM
    stored = grey_with_bars((96, 192), (16, 16, 0, 0)).convert("RGB")
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "rotated.jpg"
    stored.save(path, "JPEG", quality=95, exif=exif)
    gray = load_gray_thumb(path, 160)
    assert gray.width > gray.height                        # upright is landscape
    m = measure_bars(gray, 12, 0.03)
    assert m["kind"] == "letterbox" and m["pad_fraction"] == pytest.approx(1 / 3, abs=0.06)


def test_thumbnail_respects_the_size_limit_and_handles_transparency(tmp_path):
    rgba = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    rgba.paste((10, 10, 10, 255), (100, 50, 300, 150))
    path = tmp_path / "t.png"
    rgba.save(path)
    gray = load_gray_thumb(path, 160)
    assert max(gray.size) == 160
    assert measure_bars(gray, 12, 0.03)["letterboxed"] is False      # transparent area counts as white