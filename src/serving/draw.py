"""Drawing the result on the picture (shared by the API and the dashboard, so both show the same boxes and colours)."""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

LABEL_COLORS = {"Reflective": (29, 158, 117), "Non-Reflective": (216, 90, 48)}


def draw_boxes(image: Image.Image, detections: list[dict]) -> bytes:
    canvas = image.convert("RGB").copy()
    pen = ImageDraw.Draw(canvas)
    width = max(2, round(max(canvas.size) / 400))
    try:
        font = ImageFont.load_default(size=max(12, round(max(canvas.size) / 50)))
    except TypeError:                                                         # older Pillow
        font = ImageFont.load_default()
    for d in detections:
        color = LABEL_COLORS.get(d["label"], (60, 60, 60))
        x0, y0, x1, y1 = d["box"]
        pen.rectangle((x0, y0, x1, y1), outline=color, width=width)
        text = f"{d['label']} {d['score']:.2f}"
        left, top, right, bottom = pen.textbbox((x0, y0), text, font=font)
        pen.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=color)
        pen.text((x0, y0), text, fill=(255, 255, 255), font=font)
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()
