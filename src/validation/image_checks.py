"""Per-image checks: pairing of image and annotation, and the upright frame (EXIF)."""
from __future__ import annotations

from src.validation.geometry import upright_size
from src.validation.issues import CRITICAL, INFO, WARNING, IssueLog


def _int(text):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def check_image_frame(row: dict, image: dict, vcfg: dict, log: IssueLog) -> dict:
    """Check one manifest row against its raw annotation. Returns a row for images.csv.

    The annotation was drawn on the UPRIGHT image. A file whose EXIF orientation is
    5-8 is stored sideways, so its upright size is width and height swapped.
    """
    image_id = row["image_id"]
    name = row["original_name"]

    if str(image.get("id")) != image_id:
        log.add("pairing_mismatch", CRITICAL, image_id, f"annotation id {image.get('id')!r} != manifest id")
    if image.get("name") != name:
        log.add("pairing_mismatch", CRITICAL, image_id, f"annotation name {image.get('name')!r} != {name!r}")
    ann = image.get("annotation") or {}
    if ann.get("key") and ann.get("key") != name:
        log.add("annotation_key_mismatch", WARNING, image_id, f"{name}: annotation key is {ann.get('key')!r}")

    file_w, file_h = _int(row.get("file_width")), _int(row.get("file_height"))
    orientation = _int(row.get("exif_orientation"))
    api_w, api_h = _int(ann.get("width")), _int(ann.get("height"))

    result = {
        "image_id": image_id, "image_name": name, "saved_filename": row.get("saved_filename", ""),
        "format": row.get("detected_format", ""), "mode": row.get("mode", ""),
        "file_w": file_w, "file_h": file_h,
        "exif_orientation": "" if orientation is None else orientation,
        "needs_transpose": False, "upright_w": None, "upright_h": None,
        "api_w": api_w, "api_h": api_h, "frame_ok": False, "megapixels": None,
    }
    if file_w is None or file_h is None:
        log.add("missing_file_size", CRITICAL, image_id, f"{name}: manifest has no file width/height")
        return result

    if orientation is not None and orientation not in range(1, 9):
        log.add("invalid_exif_orientation", INFO, image_id,
                f"{name}: EXIF orientation value {orientation} is not valid; treated as 'no rotation'")
    needs_transpose = orientation in range(2, 9)
    up_w, up_h = upright_size(file_w, file_h, orientation)
    result.update(needs_transpose=needs_transpose, upright_w=up_w, upright_h=up_h,
                  megapixels=round(up_w * up_h / 1e6, 3))

    if (up_w, up_h) == (api_w, api_h):
        result["frame_ok"] = True
        if needs_transpose:
            log.add("exif_transpose_required", INFO, image_id,
                    f"{name}: stored {file_w}x{file_h}, upright {up_w}x{up_h} (orientation {orientation})")
    else:
        log.add("frame_mismatch", CRITICAL, image_id,
                f"{name}: upright size {up_w}x{up_h} != annotation size {api_w}x{api_h}")

    mode = row.get("mode", "")
    if mode == "RGBA":
        log.add("alpha_channel", INFO, image_id, f"{name}: RGBA image (has transparency channel)")
    elif mode and mode != "RGB":
        log.add("non_rgb_mode", INFO, image_id, f"{name}: image mode {mode}")
    if str(row.get("extension_mismatch", "")).lower() == "true":
        log.add("extension_mismatch", WARNING, image_id, f"{name}: file extension does not match real format")
    if result["megapixels"] and result["megapixels"] > vcfg["large_image_megapixels"]:
        log.add("large_image", INFO, image_id, f"{name}: {result['megapixels']} megapixels")
    if min(up_w, up_h) < vcfg["small_image_side_px"]:
        log.add("small_image", INFO, image_id, f"{name}: shortest side {min(up_w, up_h)}px")
    return result