"""Pure geometry helpers (no files, no network).

All boxes are (xmin, ymin, xmax, ymax) in pixels, in the UPRIGHT image frame.
"""
from __future__ import annotations

import math

Box = tuple[float, float, float, float]


def to_float_points(points) -> list[tuple[float, float]] | None:
    """Convert raw polygon points to floats. Returns None if any point is malformed."""
    result: list[tuple[float, float]] = []
    try:
        for point in points:
            x, y = float(point[0]), float(point[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            result.append((x, y))
    except (TypeError, ValueError, IndexError):
        return None
    return result


def polygon_bbox(points) -> Box:
    """Smallest upright rectangle containing the polygon."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def polygon_area(points) -> float:
    """Polygon area by the shoelace formula."""
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> Box:
    """Centre-based box (Roboflow x, y, width, height) to corner-based box."""
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_overshoot(box: Box, width: float, height: float) -> float:
    """How many pixels the box sticks out of the image (0 if fully inside)."""
    return max(0.0, -box[0], -box[1], box[2] - width, box[3] - height)


def clip_box(box: Box, width: float, height: float) -> Box:
    return (
        min(max(box[0], 0.0), width),
        min(max(box[1], 0.0), height),
        min(max(box[2], 0.0), width),
        min(max(box[3], 0.0), height),
    )


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def upright_size(width: int, height: int, orientation) -> tuple[int, int]:
    """Image size after applying the EXIF orientation (values 5-8 swap width and height)."""
    if orientation in (5, 6, 7, 8):
        return height, width
    return width, height