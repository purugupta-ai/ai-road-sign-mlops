"""Parse the RAW Roboflow annotation of one image into validated objects.

Rules:
  * A polygon (>= min points) is the source of truth. Its enclosing rectangle is
    DERIVED from the points and compared with Roboflow's own x/y/width/height.
  * An object with no points but a valid x/y/width/height is a rectangle
    (centre-based convention, to be confirmed visually in the overlays).
  * Anything else is reported as CRITICAL. Nothing is silently dropped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.validation.geometry import (
    box_area, box_overshoot, clip_box, cxcywh_to_xyxy, iou,
    polygon_area, polygon_bbox, to_float_points,
)
from src.validation.issues import CRITICAL, INFO, WARNING, IssueLog


@dataclass
class ParsedObject:
    image_id: str
    image_name: str
    obj_index: int
    label: str
    class_id: int
    kind: str                 # "polygon" or "rectangle"
    n_points: int
    img_w: float              # upright image size (from the annotation)
    img_h: float
    x_min: float              # derived enclosing box, clipped to the image
    y_min: float
    x_max: float
    y_max: float
    polygon_area: float       # for rectangles this equals the box area
    fill_ratio: float         # polygon area / box area (1.0 = box fits perfectly)
    api_box_max_diff: float | None   # largest gap to Roboflow's own box (polygons only)
    clipped_px: float         # how far the box stuck out of the image before clipping
    confidence_raw: str       # the 'confidence' field if present ("" when blank)

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    @property
    def box_w(self) -> float:
        return self.x_max - self.x_min

    @property
    def box_h(self) -> float:
        return self.y_max - self.y_min

    @property
    def area_ratio(self) -> float:
        return (self.box_w * self.box_h) / (self.img_w * self.img_h)


def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_object(raw, index, image_id, name, width, height, class_ids, vcfg, log):
    where = f"{name} object {index}"
    label = raw.get("label")
    if label not in class_ids:
        log.add("unknown_class", CRITICAL, image_id, f"{where}: label {label!r} is not in class_names")
        return None

    api = [_num(raw.get(k)) for k in ("x", "y", "width", "height")]
    api_ok = None not in api and api[2] > 0 and api[3] > 0

    raw_points = raw.get("points")
    points = None
    if raw_points:
        points = to_float_points(raw_points)
        if points is None:
            log.add("malformed_polygon", CRITICAL, image_id, f"{where}: polygon points are not numeric")
            return None

    if points is not None:
        if len(points) < vcfg["min_polygon_points"]:
            log.add("polygon_too_few_points", CRITICAL, image_id,
                    f"{where}: only {len(points)} points")
            return None
        area = polygon_area(points)
        if area <= 0:
            log.add("polygon_zero_area", CRITICAL, image_id, f"{where}: polygon has zero area")
            return None
        box = polygon_bbox(points)
        kind, n_points = "polygon", len(points)
        api_diff = None
        if api_ok:
            derived = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1])
            api_diff = max(abs(a - b) for a, b in zip(derived, api))
            if api_diff > vcfg["api_box_tolerance_px"]:
                log.add("api_box_mismatch", WARNING, image_id,
                        f"{where}: derived box differs from Roboflow's by {api_diff:.3f}px")
        else:
            log.add("api_box_missing", INFO, image_id, f"{where}: no Roboflow x/y/width/height to compare")
        fill = area / box_area(box)
    elif api_ok:
        box = cxcywh_to_xyxy(*api)
        object_type = raw.get("type")
        kind = "rectangle" if not object_type else str(object_type)
        if kind != "rectangle":
            log.add("unsupported_object_type", WARNING, image_id,
                    f"{where}: type {kind!r} without points; used Roboflow's box")
        n_points, area, fill, api_diff = 0, box_area(box), 1.0, None
    else:
        log.add("unusable_object", CRITICAL, image_id,
                f"{where}: no polygon points and no valid x/y/width/height")
        return None

    confidence = raw.get("confidence")
    confidence_raw = "" if confidence is None else str(confidence).strip()
    if confidence_raw:
        log.add("object_has_confidence", WARNING, image_id,
                f"{where}: has confidence {confidence_raw!r} (could be a model prediction)")

    overshoot = box_overshoot(box, width, height)
    if overshoot > vcfg["bounds_critical_px"]:
        log.add("out_of_bounds", CRITICAL, image_id,
                f"{where}: sticks out of the image by {overshoot:.1f}px")
    elif overshoot > vcfg["bounds_ok_px"]:
        log.add("out_of_bounds", WARNING, image_id,
                f"{where}: sticks out by {overshoot:.1f}px (clipped)")
    box = clip_box(box, width, height)

    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw <= 0 or bh <= 0:
        log.add("degenerate_box", CRITICAL, image_id, f"{where}: box has no area after clipping")
        return None
    if min(bw, bh) < vcfg["min_box_side_px"]:
        log.add("tiny_box", WARNING, image_id, f"{where}: box is only {bw:.1f} x {bh:.1f}px")

    return ParsedObject(
        image_id=image_id, image_name=name, obj_index=index, label=label,
        class_id=class_ids[label], kind=kind, n_points=n_points,
        img_w=width, img_h=height,
        x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3],
        polygon_area=area, fill_ratio=fill, api_box_max_diff=api_diff,
        clipped_px=overshoot, confidence_raw=confidence_raw,
    )


def parse_image(image: dict, class_ids: dict[str, int], vcfg: dict, log: IssueLog) -> list[ParsedObject]:
    """Parse all objects of one image (the 'image' block of the raw JSON)."""
    image_id = str(image.get("id", ""))
    name = str(image.get("name", ""))
    ann = image.get("annotation") or {}
    if not ann:
        log.add("no_annotation", WARNING, image_id, f"{name}: image has no annotation block")
        return []
    width, height = _num(ann.get("width")), _num(ann.get("height"))
    if not width or not height or width <= 0 or height <= 0:
        log.add("bad_annotation_size", CRITICAL, image_id, f"{name}: annotation has no valid width/height")
        return []
    boxes = ann.get("boxes") or []
    if not boxes:
        log.add("no_objects", WARNING, image_id, f"{name}: annotation contains no objects")
    objects = []
    for index, raw in enumerate(boxes):
        parsed = _parse_object(raw, index, image_id, name, width, height, class_ids, vcfg, log)
        if parsed is not None:
            objects.append(parsed)
    return objects


def check_duplicate_objects(objects: list[ParsedObject], vcfg: dict, log: IssueLog) -> None:
    """Flag objects of ONE image that overlap almost completely."""
    threshold = vcfg["duplicate_object_iou"]
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            a, b = objects[i], objects[j]
            overlap = iou(a.box, b.box)
            if overlap < threshold:
                continue
            detail = (f"{a.image_name}: objects {a.obj_index} ({a.label}, {a.kind}) and "
                      f"{b.obj_index} ({b.label}, {b.kind}) overlap with IoU {overlap:.2f}")
            check = "possible_duplicate_object" if a.label == b.label else "overlapping_different_class"
            log.add(check, WARNING, a.image_id, detail)