"""Overlay sheets for human review.

Draws the raw annotations on the UPRIGHT image (EXIF rotation applied):
  * polygon outline in the class colour (green = Reflective, red = Non-Reflective)
  * the enclosing box derived from the polygon (thin line, same colour)
  * rectangle objects (no polygon points) in magenta

Output: contact sheets (JPEG) in artifacts/overlays/, plus index.txt listing the
images of every sheet in reading order. The folder holds derived files only and is
ignored by Git. Nothing in data/raw is modified.

    python -m src.validation.overlays
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.validation.common import load_config, resolve
from src.validation.geometry import cxcywh_to_xyxy, polygon_bbox, to_float_points
from src.validation.raw_integrity import load_manifest

CLASS_COLOURS = {"Reflective": (0, 160, 0), "Non-Reflective": (230, 0, 0)}
RECT_COLOUR = (230, 0, 230)
UNKNOWN_COLOUR = (120, 120, 120)
SHORT = {"Reflective": "R", "Non-Reflective": "NR"}
CAPTION_H = 26


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                      # very old Pillow without the size argument
        return ImageFont.load_default()


def load_upright_rgb(path: Path) -> Image.Image:
    """Open an image, apply its EXIF rotation, and return plain RGB."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return im.convert("RGB")


def shapes_from_raw(raw_boxes: list[dict]) -> list[tuple]:
    """(index, label, kind, points_or_None, box) for every drawable object."""
    shapes = []
    for index, raw in enumerate(raw_boxes):
        label = raw.get("label")
        points = to_float_points(raw["points"]) if raw.get("points") else None
        if points and len(points) >= 3:
            shapes.append((index, label, "polygon", points, polygon_bbox(points)))
            continue
        try:
            box = cxcywh_to_xyxy(*(float(raw[k]) for k in ("x", "y", "width", "height")))
        except (KeyError, TypeError, ValueError):
            continue
        shapes.append((index, label, "rectangle", None, box))
    return shapes


def make_tile(path: Path, raw_boxes: list[dict], title: str, tile_size, crop: bool = False) -> Image.Image:
    """One image with its annotations drawn on, plus a caption strip below."""
    tile_w, tile_h = tile_size
    image = load_upright_rgb(path)
    shapes = shapes_from_raw(raw_boxes)

    x0 = y0 = 0
    if crop and shapes:                    # zoom to the union of all objects
        ux0 = min(s[4][0] for s in shapes)
        uy0 = min(s[4][1] for s in shapes)
        ux1 = max(s[4][2] for s in shapes)
        uy1 = max(s[4][3] for s in shapes)
        mx, my = (ux1 - ux0) * 0.4 + 12, (uy1 - uy0) * 0.4 + 12
        x0, y0 = max(0, int(ux0 - mx)), max(0, int(uy0 - my))
        x1, y1 = min(image.width, int(ux1 + mx) + 1), min(image.height, int(uy1 + my) + 1)
        image = image.crop((x0, y0, x1, y1))

    scale = min(tile_w / image.width, tile_h / image.height)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(new_size, Image.Resampling.LANCZOS)    # resize BEFORE drawing

    draw = ImageDraw.Draw(image)
    font = _font(16)

    def tx(x: float) -> float:
        return (x - x0) * scale

    def ty(y: float) -> float:
        return (y - y0) * scale

    for index, label, kind, points, box in shapes:
        colour = RECT_COLOUR if kind == "rectangle" else CLASS_COLOURS.get(label, UNKNOWN_COLOUR)
        rect = (tx(box[0]), ty(box[1]), tx(box[2]), ty(box[3]))
        if kind == "polygon":
            scaled = [(tx(px), ty(py)) for px, py in points]
            draw.line(scaled + [scaled[0]], fill=colour, width=3)
            draw.rectangle(rect, outline=colour, width=1)
        else:
            draw.rectangle(rect, outline=colour, width=3)
        draw.text((rect[0] + 2, max(0.0, rect[1] - 18)), f"{index}:{SHORT.get(label, str(label)[:3])}",
                  fill=colour, font=font)

    tile = Image.new("RGB", (tile_w, tile_h + CAPTION_H), (255, 255, 255))
    tile.paste(image, ((tile_w - new_size[0]) // 2, (tile_h - new_size[1]) // 2))
    d = ImageDraw.Draw(tile)
    d.rectangle((0, 0, tile_w - 1, tile_h + CAPTION_H - 1), outline=(200, 200, 200))
    d.text((4, tile_h + 4), title[:62], fill=(0, 0, 0), font=_font(14))
    return tile


def make_sheet(tiles: list[Image.Image], cols: int) -> Image.Image:
    rows = -(-len(tiles) // cols)
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))
    return sheet


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ocfg, paths = cfg["overlays"], cfg["paths"]
    raw_dir = resolve(paths["raw_dir"])
    validated = resolve(paths["validated_dir"])
    out_dir = resolve(ocfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):        # derived files only, safe to rebuild
        old.unlink()

    manifest = {r["image_id"]: r for r in load_manifest(raw_dir)}
    objects = _read_csv(validated / "objects.csv")
    issues = _read_csv(validated / "issues.csv")
    images = {r["image_id"]: r for r in _read_csv(validated / "images.csv")}
    rng = random.Random(int(ocfg["seed"]))
    tile_size = tuple(ocfg["tile_size"])
    cols = int(ocfg["columns"])
    per_sheet = cols * int(ocfg["rows_per_sheet"])
    ann_dir = raw_dir / paths["annotations_subdir"]
    images_dir = raw_dir / paths["images_subdir"]

    def tile_for(image_id: str, prefix: str = "", crop: bool = False):
        row = manifest[image_id]
        image = json.loads((ann_dir / row["annotation_file"]).read_text(encoding="utf-8"))["image"]
        boxes = (image.get("annotation") or {}).get("boxes") or []
        title = f"{prefix}{row['original_name']}"
        return make_tile(images_dir / row["saved_filename"], boxes, title, tile_size, crop), title

    def sample(items, n):
        items = sorted(items)
        return rng.sample(items, min(n, len(items)))

    index_lines: list[str] = []

    def save_sheets(name: str, entries: list) -> None:
        for number, start in enumerate(range(0, len(entries), per_sheet), start=1):
            chunk = entries[start:start + per_sheet]
            filename = f"{name}_{number}.jpg"
            make_sheet([t for t, _ in chunk], cols).save(out_dir / filename, "JPEG", quality=85)
            # extend() changes the shared list in place. "+=" would turn index_lines into a
            # new local variable of this inner function and cause an UnboundLocalError.
            index_lines.append(f"{filename}  (left to right, top to bottom)")
            index_lines.extend(f"   {i + 1:2d}. {title}" for i, (_, title) in enumerate(chunk))
            print(f"wrote {filename}  ({len(chunk)} images)")

    # 1. EXIF-rotated images: do the polygons sit on the signs after rotating upright?
    rotated = [i for i, r in images.items() if r["needs_transpose"] == "True" or r["exif_orientation"] == "0"]
    save_sheets("1_exif_rotated", [tile_for(i, "[EXIF] ") for i in sorted(rotated)])

    # 2. Rectangle objects: is the centre-based convention right? Are mixed images double-labelled?
    rect_ids = {o["image_id"] for o in objects if o["kind"] == "rectangle"}
    poly_ids = {o["image_id"] for o in objects if o["kind"] == "polygon"}
    n_rect = int(ocfg["rectangle_samples_each"])
    entries = [tile_for(i, "[rect only] ") for i in sample(rect_ids - poly_ids, n_rect)]
    entries += [tile_for(i, "[rect+polygon] ") for i in sample(rect_ids & poly_ids, n_rect)]
    save_sheets("2_rectangles", entries)

    # 3. Overlapping objects (zoomed): one sign labelled several times, or several signs?
    dup_ids = {i["image_id"] for i in issues
               if i["check"] in ("possible_duplicate_object", "overlapping_different_class")}
    save_sheets("3_duplicate_objects", [tile_for(i, "[overlap] ", crop=True) for i in sorted(dup_ids)])

    # 4. Random sample per class: general label quality
    labels = sorted({o["label"] for o in objects})
    entries = []
    for label in labels:
        ids = {o["image_id"] for o in objects if o["label"] == label}
        entries += [tile_for(i, f"[{SHORT.get(label, label)}] ") for i in sample(ids, int(ocfg["random_per_class"]))]
    save_sheets("4_random", entries)

    # 5. Look-alike pairs: truly the same scene? same label?
    pairs_path = validated / "near_duplicate_pairs.csv"
    if pairs_path.is_file():
        limit = int(cfg["near_duplicates"]["max_bits_provisional"])
        pairs = [p for p in _read_csv(pairs_path) if int(p["distance"]) <= limit]

        def no_common(p):
            return not (set(p["classes_a"].split("+")) & set(p["classes_b"].split("+")))

        conflict = [p for p in pairs if no_common(p)]
        others = sorted((p for p in pairs if not no_common(p)), key=lambda p: (p["image_id_a"], p["image_id_b"]))
        chosen = rng.sample(others, min(int(ocfg["pair_samples"]), len(others)))
        for name, rows in (("5a_pairs_different_class", conflict), ("5b_pairs_sample", chosen)):
            entries = []
            for p in rows:
                tag = f"[d={p['distance']} {p['matched_variant']}] "
                entries.append(tile_for(p["image_id_a"], tag + "A " + p["classes_a"] + " "))
                entries.append(tile_for(p["image_id_b"], tag + "B " + p["classes_b"] + " "))
            if entries:
                save_sheets(name, entries)

    (out_dir / "index.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"\nSheets are in: {out_dir}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create overlay sheets for visual review")
    p.add_argument("--config", default="configs/data_config.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))