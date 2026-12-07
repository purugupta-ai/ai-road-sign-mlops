"""The PDF report of a detection run (one picture or a batch). No Streamlit in here, so it is testable."""
from __future__ import annotations

import io
import time
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.dashboard import exports

NAVY, TEAL, ORANGE, SLATE, MIST = (colors.HexColor(c) for c in ("#0F1F3D", "#1D9E75", "#D85A30", "#5B6B86", "#E6ECF5"))
LABEL_COLOR = {"Reflective": TEAL, "Non-Reflective": ORANGE}
WIDTH = A4[0] - 4 * cm


def _text(value) -> str:
    """Safe for Paragraph: Helvetica has no glyphs beyond Latin-1, so other characters become '?'."""
    return escape(str(value).encode("latin-1", "replace").decode("latin-1"))


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {"title": ParagraphStyle("t", parent=base["Title"], textColor=colors.white, fontSize=20, leading=24, alignment=0, spaceAfter=2),
            "sub": ParagraphStyle("s", parent=base["Normal"], textColor=colors.HexColor("#BFD0E8"), fontSize=10),
            "h2": ParagraphStyle("h2", parent=base["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=10, spaceAfter=4),
            "h3": ParagraphStyle("h3", parent=base["Heading3"], textColor=NAVY, fontSize=11, spaceBefore=6, spaceAfter=3),
            "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1F2A44")),
            "small": ParagraphStyle("sm", parent=base["Normal"], fontSize=8, leading=10, textColor=SLATE),
            "kpi_n": ParagraphStyle("kn", parent=base["Normal"], fontSize=18, leading=22, textColor=NAVY, alignment=1),
            "kpi_k": ParagraphStyle("kk", parent=base["Normal"], fontSize=7.5, textColor=SLATE, alignment=1)}


def _jpeg(png: bytes, longest: int = 1400) -> io.BytesIO:
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image.thumbnail((longest, longest))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    out.seek(0)
    return out


def _fit(png: bytes, max_w: float, max_h: float) -> PdfImage:
    buffer = _jpeg(png)
    w, h = Image.open(buffer).size
    buffer.seek(0)
    scale = min(max_w / w, max_h / h)
    return PdfImage(buffer, width=w * scale, height=h * scale)


def _grid(rows: list[list], widths: list[float], header: bool = True) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1F2A44")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, MIST), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    table.setStyle(TableStyle(style))
    return table


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(2 * cm, 1.1 * cm, "Road-sign reflectivity report - decision support, to be confirmed by a person")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(run: dict, review_below: float, caveats: list[str] | None = None) -> bytes:
    """run: {"model": info, "confidence", "seconds", "results": [...], "uploads": {name: bytes}} as kept by the Detect page."""
    st = _styles()
    results, uploads, model = run["results"], run["uploads"], run["model"]
    summary = exports.summarise(results)
    flagged = sum(1 for r in results if r["ok"] for d in r["detections"] if d["score"] < review_below)
    story = []

    band = Table([[Paragraph("Road-sign reflectivity report", st["title"])], [Paragraph(_text(time.strftime("Generated %d %B %Y, %H:%M UTC", time.gmtime())), st["sub"])]],
                 colWidths=[WIDTH])
    band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 14), ("TOPPADDING", (0, 0), (0, 0), 14),
                              ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    story += [band, Spacer(1, 10)]

    kpis = [("PICTURES", summary["images"], NAVY), ("SIGNS FOUND", summary["signs"], NAVY), ("REFLECTIVE", summary["by_label"].get("Reflective", 0), TEAL),
            ("NON-REFLECTIVE", summary["by_label"].get("Non-Reflective", 0), ORANGE), ("TO REVIEW", flagged, SLATE)]
    cells = [[Paragraph(f'<font color="{c.hexval().replace("0x", "#")}">{n}</font>', st["kpi_n"]) for _, n, c in kpis], [Paragraph(k, st["kpi_k"]) for k, _, _ in kpis]]
    kpi = Table(cells, colWidths=[WIDTH / 5] * 5)
    kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, MIST), ("INNERGRID", (0, 0), (-1, -1), 0.3, MIST), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7F9FC")),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [kpi, Spacer(1, 8)]

    meta = [["Model", _text(f"{model['registered_model']} v{model['version']} ({model['architecture']})")],
            ["Alias", _text(model.get("alias", ""))], ["Confidence used", f"{run['confidence']:.2f}  (detections below {review_below:.2f} are flagged for review)"],
            ["Mean time per picture", f"{summary['mean_seconds']:.2f} s"], ["Training run", _text(model.get("training_run") or "-")]]
    story += [Paragraph("Run details", st["h2"]), _grid([[Paragraph(a, st["body"]), Paragraph(b, st["body"])] for a, b in meta], [4.2 * cm, WIDTH - 4.2 * cm], header=False)]

    if len(results) > 1:
        rows = [["Picture", "Signs", "Reflective", "Non-Reflective", "Review", "Status"]]
        for r in results:
            if not r["ok"]:
                rows.append([_text(r["filename"]), "-", "-", "-", "-", "failed"])
                continue
            ref = sum(d["label"] == "Reflective" for d in r["detections"])
            rows.append([_text(r["filename"])[:48], len(r["detections"]), ref, len(r["detections"]) - ref,
                         sum(d["score"] < review_below for d in r["detections"]), "ok" if r["detections"] else "no sign found"])
        story += [Paragraph("Overview", st["h2"]), _grid(rows, [6.2 * cm, 1.6 * cm, 2.2 * cm, 2.8 * cm, 1.8 * cm, WIDTH - 14.6 * cm])]

    story += [PageBreak()] if len(results) > 1 else [Spacer(1, 6)]
    for number, r in enumerate(results, 1):
        title = Paragraph(f"{number}. {_text(r['filename'])}" if len(results) > 1 else _text(r["filename"]), st["h2"])
        if not r["ok"]:
            story.append(KeepTogether([title, Paragraph(f"This picture could not be used: {_text(r['error'])}", st["body"])]))
            continue
        png = exports.annotated_png(uploads[r["filename"]], r["detections"])
        block = [title, _fit(png, WIDTH, 9.5 * cm if len(results) == 1 else 9 * cm), Spacer(1, 4)]
        if r["detections"]:
            rows = [["#", "Label", "Score", "Box (x0, y0, x1, y1) px", "Size px", "Review"]]
            for i, d in enumerate(r["detections"], 1):
                x0, y0, x1, y1 = (round(v) for v in d["box"])
                rows.append([i, d["label"], f"{d['score']:.2f}", f"{x0}, {y0}, {x1}, {y1}", f"{x1 - x0} x {y1 - y0}", "review" if d["score"] < review_below else ""])
            table = _grid(rows, [0.9 * cm, 3.4 * cm, 1.7 * cm, 5.6 * cm, 2.6 * cm, WIDTH - 14.2 * cm])
            table.setStyle(TableStyle([("TEXTCOLOR", (1, i), (1, i), LABEL_COLOR.get(d["label"], NAVY)) for i, d in enumerate(r["detections"], 1)]
                                      + [("FONTNAME", (1, 1), (1, -1), "Helvetica-Bold")]))
            block.append(table)
        else:
            block.append(Paragraph("No sign was found in this picture.", st["body"]))
        if r.get("unclassified_small"):
            block.append(Paragraph(f"{r['unclassified_small']} very small sign(s) were seen but are too small to classify.", st["small"]))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 12))

    notes = ["Detection scores show how sure the model is; they are not probabilities of damage.",
             "Small or far-away signs are found less often, and an empty result does not prove there is no sign.",
             "A Non-Reflective detection or a low score should be confirmed by a person before maintenance is ordered."] + [c for c in (caveats or [])]
    story += [Paragraph("Notes and limits", st["h2"])] + [Paragraph("- " + _text(n), st["body"]) for n in notes]

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Road-sign reflectivity report", author="Road-sign reflectivity dashboard").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out.getvalue()


def build_compare_pdf(name: str, data: bytes, a_alias: str, ra: dict, b_alias: str, rb: dict, match: dict, shared_conf: float | None,
                      caveats: list[str] | None = None) -> bytes:
    """Report of one picture through two models: both annotated pictures side by side, how much they agree and every detection of each."""
    st = _styles()
    story = []
    band = Table([[Paragraph("Model comparison report", st["title"])], [Paragraph(_text(time.strftime("Generated %d %B %Y, %H:%M UTC", time.gmtime())), st["sub"])]], colWidths=[WIDTH])
    band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 14), ("TOPPADDING", (0, 0), (0, 0), 14), ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    story += [band, Spacer(1, 8), Paragraph(f"Picture: {_text(name)}", st["h2"])]

    half = WIDTH / 2 - 0.2 * cm
    images = Table([[_fit(exports.annotated_png(data, ra["detections"]), half, 8.5 * cm), _fit(exports.annotated_png(data, rb["detections"]), half, 8.5 * cm)],
                    [Paragraph(f"<b>{_text(a_alias)}</b> - {_text(ra['model']['registered_model'])} v{ra['model']['version']}", st["body"]),
                     Paragraph(f"<b>{_text(b_alias)}</b> - {_text(rb['model']['registered_model'])} v{rb['model']['version']}", st["body"])]], colWidths=[WIDTH / 2] * 2)
    images.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    story += [images, Spacer(1, 8)]

    kpis = [("AGREE", len(match["agree"]), TEAL), ("DIFFERENT LABEL", len(match["label_differs"]), ORANGE), (f"ONLY {a_alias}".upper()[:18], len(match["only_a"]), NAVY),
            (f"ONLY {b_alias}".upper()[:18], len(match["only_b"]), NAVY)]
    cells = [[Paragraph(f'<font color="{c.hexval().replace("0x", "#")}">{n}</font>', st["kpi_n"]) for _, n, c in kpis], [Paragraph(_text(k), st["kpi_k"]) for k, _, _ in kpis]]
    kpi = Table(cells, colWidths=[WIDTH / 4] * 4)
    kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, MIST), ("INNERGRID", (0, 0), (-1, -1), 0.3, MIST), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7F9FC")),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [Paragraph("Agreement", st["h2"]), kpi, Spacer(1, 4)]
    strictness = (f"both models used the same confidence of {shared_conf:.2f}" if shared_conf is not None else
                  f"each model used its own operating confidence ({a_alias} {ra['confidence_used']:.2f}, {b_alias} {rb['confidence_used']:.2f})")
    story.append(Paragraph(f"Confidence: {strictness}. Time per picture: {a_alias} {ra['seconds']:.2f} s, {b_alias} {rb['seconds']:.2f} s.", st["small"]))

    differences = ([["Result", a_alias, b_alias]]
                   + [["label differs", f"{x['a']['label']} {x['a']['score']:.2f}", f"{x['b']['label']} {x['b']['score']:.2f}"] for x in match["label_differs"]]
                   + [[f"only {a_alias}", f"{d['label']} {d['score']:.2f}", "-"] for d in match["only_a"]]
                   + [[f"only {b_alias}", "-", f"{d['label']} {d['score']:.2f}"] for d in match["only_b"]])
    story.append(Paragraph("Where they differ", st["h2"]))
    if len(differences) > 1:
        story += [_grid([[_text(c) for c in row] for row in differences], [4.5 * cm, (WIDTH - 4.5 * cm) / 2, (WIDTH - 4.5 * cm) / 2]),
                  Paragraph("Signs the models disagree on are the ones worth a human look.", st["small"])]
    else:
        story.append(Paragraph("The two models give the same answer on this picture.", st["body"]))

    for alias, r in ((a_alias, ra), (b_alias, rb)):
        story.append(Paragraph(f"All detections - {_text(alias)}", st["h3"]))
        if r["detections"]:
            rows = [["#", "Label", "Score", "Box (x0, y0, x1, y1) px"]] + [
                [i, d["label"], f"{d['score']:.2f}", ", ".join(str(round(v)) for v in d["box"])] for i, d in enumerate(r["detections"], 1)]
            story.append(_grid(rows, [0.9 * cm, 4 * cm, 2 * cm, WIDTH - 6.9 * cm]))
        else:
            story.append(Paragraph("No sign found.", st["body"]))
    notes = ["Both models predicted the same picture; a difference is not by itself proof that one is wrong.",
             "A Non-Reflective detection or a low score should be confirmed by a person before maintenance is ordered."] + list(caveats or [])
    story += [Paragraph("Notes and limits", st["h2"])] + [Paragraph("- " + _text(n), st["body"]) for n in notes]

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Model comparison report", author="Road-sign reflectivity dashboard").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out.getvalue()
