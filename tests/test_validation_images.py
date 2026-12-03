from src.validation.image_checks import check_image_frame
from src.validation.issues import CRITICAL, INFO, WARNING, IssueLog


def make_row(**overrides):
    row = {"image_id": "i1", "original_name": "a.jpg", "saved_filename": "a.jpg",
           "detected_format": "JPEG", "mode": "RGB", "file_width": "640", "file_height": "480",
           "exif_orientation": "", "extension_mismatch": "False"}
    row.update(overrides)
    return row


def make_image(width=640, height=480, name="a.jpg", image_id="i1"):
    return {"id": image_id, "name": name,
            "annotation": {"key": name, "width": width, "height": height, "boxes": []}}


def sev(log, check):
    return {i.severity for i in log.items if i.check == check}


def test_normal_image_has_no_issues(vcfg):
    log = IssueLog()
    result = check_image_frame(make_row(), make_image(), vcfg, log)
    assert result["frame_ok"] is True and log.items == []


def test_exif_orientation_6_is_accepted_when_annotation_is_upright(vcfg):
    log = IssueLog()
    row = make_row(file_width="4000", file_height="3000", exif_orientation="6")
    result = check_image_frame(row, make_image(3000, 4000), vcfg, log)
    assert result["frame_ok"] is True and result["needs_transpose"] is True
    assert (result["upright_w"], result["upright_h"]) == (3000, 4000)
    assert sev(log, "exif_transpose_required") == {INFO}


def test_size_mismatch_is_critical(vcfg):
    log = IssueLog()
    result = check_image_frame(make_row(), make_image(480, 640), vcfg, log)
    assert result["frame_ok"] is False and sev(log, "frame_mismatch") == {CRITICAL}


def test_invalid_exif_orientation_zero_is_treated_as_no_rotation(vcfg):
    log = IssueLog()
    result = check_image_frame(make_row(exif_orientation="0"), make_image(), vcfg, log)
    assert result["frame_ok"] is True and result["needs_transpose"] is False
    assert sev(log, "invalid_exif_orientation") == {INFO}


def test_name_and_id_mismatch_are_critical(vcfg):
    log = IssueLog()
    check_image_frame(make_row(), make_image(name="other.jpg"), vcfg, log)
    assert sev(log, "pairing_mismatch") == {CRITICAL}
    log2 = IssueLog()
    check_image_frame(make_row(), make_image(image_id="zzz"), vcfg, log2)
    assert sev(log2, "pairing_mismatch") == {CRITICAL}


def test_rgba_extension_and_size_flags(vcfg):
    log = IssueLog()
    row = make_row(mode="RGBA", extension_mismatch="True", file_width="60", file_height="50")
    check_image_frame(row, make_image(60, 50), vcfg, log)
    assert sev(log, "alpha_channel") == {INFO}
    assert sev(log, "extension_mismatch") == {WARNING}
    assert sev(log, "small_image") == {INFO}


def test_large_image_is_informational(vcfg):
    log = IssueLog()
    check_image_frame(make_row(file_width="5312", file_height="4160"), make_image(5312, 4160), vcfg, log)
    assert sev(log, "large_image") == {INFO}


def test_missing_file_size_is_critical(vcfg):
    log = IssueLog()
    check_image_frame(make_row(file_width=""), make_image(), vcfg, log)
    assert sev(log, "missing_file_size") == {CRITICAL}