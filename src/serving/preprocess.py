"""Prepare an uploaded picture exactly like the training pictures: upright, solid black bars cut.

The models were trained on pictures whose EXIF rotation was applied and whose black bars were cut
(src.processing.build_dataset). A picture sent to the API must go through the same two steps, or the
model sees something it never saw. The boxes the model returns are then moved back to the coordinates of
the upright picture that was uploaded, so they can be drawn on it.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image

from src.processing.build_dataset import content_box_result
from src.validation.letterbox import load_gray_thumb, measure_bars
from src.validation.overlays import load_upright_rgb


class ImageRejected(ValueError):
    """The upload is not a usable picture (the message is safe to show to the caller)."""


@dataclass
class Prepared:
    image: Image.Image              # what the model sees
    offset: tuple[int, int]         # where the model's picture starts inside the upright upload
    upright_size: tuple[int, int]   # size of the upright upload
    bars_cut: bool
    note: str = ""


def open_checked(data: bytes, max_megapixels: float, min_side: int) -> tuple[int, int]:
    """Size of the picture, read from its header before anything large is decoded."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
            im.verify()
    except Exception as error:                                               # noqa: BLE001 - any decode problem is a bad upload
        raise ImageRejected("the file is not a readable image") from error
    if width * height > max_megapixels * 1_000_000:
        raise ImageRejected(f"the image is {width * height / 1e6:.0f} megapixels; the limit is {max_megapixels:g}")
    if min(width, height) < min_side:
        raise ImageRejected(f"the image is too small ({width}x{height}); the shorter side must be at least {min_side} px")
    return width, height


def prepare(data: bytes, pcfg: dict, lcfg: dict) -> Prepared:
    """pcfg/lcfg are the processing and letterbox sections of data_config.yaml (the values used in training)."""
    full = load_upright_rgb(io.BytesIO(data))
    note = ""
    if pcfg.get("crop_bars", True):
        gray = load_gray_thumb(io.BytesIO(data), int(lcfg["thumb_max_side"]))
        flagged = measure_bars(gray, int(lcfg["black_max_value"]), float(lcfg["min_pad_fraction"]))["letterboxed"]
        if flagged:
            box, reason = content_box_result(full, int(pcfg.get("bar_threshold", lcfg["black_max_value"])),
                                             float(pcfg["min_content_fraction"]))
            if box is not None:
                return Prepared(full.crop(box), (box[0], box[1]), full.size, True)
            note = f"black bars detected but not cut: {reason}"
    return Prepared(full, (0, 0), full.size, False, note)
