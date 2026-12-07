from __future__ import annotations

import time
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard import exports, report, ui
from src.dashboard.api import ApiError

ui.setup("Detect road signs", "Upload one picture, many pictures or a zip. Every sign is boxed and labelled Reflective or Non-Reflective.", "🔎")
ui.sidebar_status()
cfg = ui.settings()
models = ui.need_api(ui.api().models)
loaded = [a for a, m in models.items() if m.get("loaded")]

with st.sidebar:
    st.markdown("### Detection settings")
    alias = st.selectbox("Model", loaded, help="production is the model released for use; challenger is the candidate that has not been promoted.")
    info = ui.need_api(ui.api().model, alias)
    use_default = st.checkbox(f"Use the model's own confidence ({info['operating_confidence']:.2f})", True,
                              help="This confidence was chosen on the validation images to give the best balance of misses and false alarms.")
    conf = None if use_default else st.slider("Confidence", 0.05, 0.95, float(info["operating_confidence"]), 0.01,
                                              help="Lower finds more (and more doubtful) signs; higher finds fewer but surer ones.")
    review = st.slider("Flag for review below", 0.10, 0.95, float(cfg["review"]["default_threshold"]), 0.01,
                       help="Detections scoring under this are marked 'review' in the tables and the CSV so a person can check them.")

mode = st.radio("Mode", ["Single picture", "Batch (many pictures or a zip)"], horizontal=True,
                help="Single: one picture, answered at once with a large view. Batch: many pictures or a zip, with a summary, gallery and downloads.")
single = mode == "Single picture"
# the uploader's key changes when "Clear" is pressed, which gives an empty uploader (the only way to remove every file at once)
upload_key = f"upload_{'one' if single else 'many'}_{st.session_state.get('clear_count', 0)}"
if single:
    one = st.file_uploader("One picture", type=["jpg", "jpeg", "png", "webp", "bmp"], help="JPEG, PNG, WEBP or BMP up to 15 MB.", key=upload_key)
    files = [one] if one else []
else:
    files = st.file_uploader("Pictures or a zip of pictures", type=["jpg", "jpeg", "png", "webp", "bmp", "zip"], accept_multiple_files=True,
                             help="JPEG, PNG, WEBP or BMP up to 15 MB each. A zip is unpacked here. Remove one picture with its x, or use Clear all.",
                             key=upload_key)
if files and st.button("🗑 Clear all pictures" if not single else "🗑 Clear picture", help="Empties the upload box so you can start a new set."):
    st.session_state["clear_count"] = st.session_state.get("clear_count", 0) + 1
    st.rerun()

if single:
    st.markdown('<div class="rs-note">One picture, JPEG / PNG / WEBP / BMP, up to 15 MB.</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="rs-note">Up to <b>{cfg["batch"]["max_pictures"]} pictures</b> per run, 15 MB each (JPEG / PNG / WEBP / BMP). '
                f'A zip may unpack to at most {cfg["batch"]["max_zip_mb"]} MB. Larger sets: run them in several batches.</div>', unsafe_allow_html=True)

uploads: dict[str, bytes] = {}
notes: list[str] = []
for f in files or []:
    data = f.getvalue()
    pictures = [(f.name, data)]
    if f.name.lower().endswith(".zip"):
        try:
            pictures, zip_notes = exports.expand_zip(data, cfg["batch"]["max_zip_mb"], cfg["batch"]["max_pictures"])
            notes += [f"{f.name}: {n}" for n in zip_notes] + ([f"{f.name}: no pictures inside"] if not pictures else [])
        except Exception as error:                                           # noqa: BLE001 - a bad zip must not stop the page
            notes.append(f"{f.name}: cannot open the zip ({error})")
            pictures = []
    for name, picture in pictures:
        base, n = name, 1
        while name in uploads:
            n += 1
            name = f"{n}_{base}"
        uploads[name] = picture
if len(uploads) > cfg["batch"]["max_pictures"]:
    notes.append(f"Only the first {cfg['batch']['max_pictures']} pictures are used in one run.")
    uploads = dict(list(uploads.items())[:cfg["batch"]["max_pictures"]])
for n in notes:
    st.warning(n)

if uploads:
    st.caption(f"{len(uploads)} picture(s) ready.")
if st.button(f"Detect in {len(uploads)} picture(s)" if uploads else "Detect", type="primary", disabled=not uploads):
    results, started, progress = [], time.time(), st.progress(0.0, text="Starting")
    names, step = list(uploads), int(cfg["batch"]["pictures_per_request"])
    try:
        if single:
            name = names[0]
            body = ui.api().predict(uploads[name], name, exports.content_type(name) or "application/octet-stream", alias, conf)
            answer = {"model": body.pop("model"), "results": []}
            results = [{"filename": name, "ok": True, **body}]
            progress.progress(1.0, text="done")
        for i in [] if single else range(0, len(names), step):
            chunk = names[i:i + step]
            answer = ui.api().predict_batch([(n, uploads[n], exports.content_type(n) or "application/octet-stream") for n in chunk], alias, conf)
            results += answer["results"]
            progress.progress(min(1.0, (i + len(chunk)) / len(names)), text=f"{min(i + len(chunk), len(names))} of {len(names)} done")
        progress.empty()
        label = f"{answer['model']['registered_model']} v{answer['model']['version']}"
        for r in results:
            r["model_label"] = label
        st.session_state.pop("pdf", None)
        st.session_state["run"] = {"id": uuid.uuid4().hex, "model": answer["model"], "confidence": conf if conf is not None else info["operating_confidence"],
                                   "seconds": round(time.time() - started, 2), "results": results, "uploads": uploads}
    except ApiError as error:
        progress.empty()
        st.error(str(error))

run = st.session_state.get("run")
if not run:
    steps = [("1", "Upload", "One picture, many pictures or a zip. Phone photos are rotated and black borders cut automatically."),
             ("2", "Detect", "Every sign is boxed and labelled Reflective or Non-Reflective with a confidence score."),
             ("3", "Review and export", "Check flagged detections, then download annotated pictures, a CSV report or the raw JSON.")]
    for column, (n, title, text) in zip(st.columns(3), steps):
        column.markdown(f'<div class="rs-step"><div class="n">{n}</div><b>{title}</b><span>{text}</span></div>', unsafe_allow_html=True)
    st.caption("Tip: for far-away or small signs, lower the confidence a little in the sidebar and check the 'review' flags.")
    st.stop()

results, summary = run["results"], exports.summarise(run["results"])
if st.button("Clear results", help="Removes the results below (the uploaded pictures stay)."):
    st.session_state.pop("run", None)
    st.session_state.pop("zip", None)
    st.rerun()
st.markdown(f"#### Results · {run['model']['registered_model']} v{run['model']['version']} · confidence {run['confidence']:.2f}")
cols = st.columns(5)
ui.card(cols[0], "Pictures", str(summary["images"]), f"{summary['failed']} failed" if summary["failed"] else "all read")
ui.card(cols[1], "Signs found", str(summary["signs"]), f"{summary['empty']} pictures without a sign")
ui.card(cols[2], "Reflective", str(summary["by_label"].get("Reflective", 0)), "", ui.TEAL)
ui.card(cols[3], "Non-Reflective", str(summary["by_label"].get("Non-Reflective", 0)), "needs attention", ui.ORANGE)
ui.card(cols[4], "Time per picture", f"{summary['mean_seconds']:.2f} s", f"{run['seconds']} s in total")
st.write("")

table = exports.rows(results, review)
flagged = sum(1 for t in table if t["review"] == "yes")
def pdf_bytes() -> bytes:
    cached = st.session_state.get("pdf")
    if not cached or cached[0] != (run["id"], review):
        st.session_state["pdf"] = ((run["id"], review), report.build_pdf(run, review, info.get("caveats")))
    return st.session_state["pdf"][1]


if single or (st.session_state.get("pdf") and st.session_state["pdf"][0] == (run["id"], review)):
    st.download_button("📄 Download PDF report", pdf_bytes(), "road_sign_report.pdf", "application/pdf", type="primary",
                       help="A printable report: summary, the annotated picture(s) and a table of every detection.")
else:
    if st.button("📄 Prepare PDF report", type="primary", help="Builds a printable report with every annotated picture. A big batch takes a few seconds."):
        with st.spinner("Building the report"):
            pdf_bytes()
        st.rerun()
tab_gallery, tab_table, tab_charts = st.tabs(["Gallery", f"Detections ({len(table)})", "Charts"])

with tab_gallery:
    if flagged:
        st.info(f"{flagged} detection(s) score below {review:.2f} and are flagged 'review' in the table.")
    per_row = 1 if single else st.radio("Pictures per row", [1, 2, 3], index=1, horizontal=True)
    grid = st.columns(per_row)
    for i, r in enumerate(results):
        with grid[i % per_row].container(border=True):
            if not r["ok"]:
                st.error(f"{r['filename']}: {r['error']}")
                continue
            png = exports.annotated_png(run["uploads"][r["filename"]], r["detections"])
            st.image(png, use_container_width=True)
            n_ref = sum(d["label"] == "Reflective" for d in r["detections"])
            n_non = len(r["detections"]) - n_ref
            st.markdown(f"**{r['filename']}** · {ui.pill(f'{n_ref} Reflective', ui.TEAL)} {ui.pill(f'{n_non} Non-Reflective', ui.ORANGE)}"
                        f" · {r['seconds']:.2f} s", unsafe_allow_html=True)
            if r["unclassified_small"]:
                st.caption(f"{r['unclassified_small']} very small sign(s) were seen but are too small to classify.")
            if single:
                st.dataframe(pd.DataFrame(table).drop(columns=["file", "model", "request_id"]), hide_index=True, use_container_width=True)
            st.download_button("Download annotated picture", png, f"{r['filename'].rsplit('.', 1)[0]}_annotated.png", "image/png", key=f"dl{i}")

with tab_table:
    frame = pd.DataFrame(table)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV report", exports.to_csv(table), "road_sign_detections.csv", "text/csv")
    c2.download_button("Download JSON (raw API results)", exports.to_json({k: v for k, v in run.items() if k != "uploads"}), "road_sign_results.json", "application/json")
    if not single and c3.button("Prepare all annotated pictures (zip)"):
        st.session_state["zip"] = exports.annotated_zip(run, run["uploads"])
    if not single and st.session_state.get("zip"):
        st.download_button("Download annotated pictures (zip)", st.session_state["zip"], "road_sign_annotated.zip", "application/zip")

with tab_charts:
    left, right = st.columns(2)
    if summary["by_label"]:
        pie = px.bar(x=list(summary["by_label"]), y=list(summary["by_label"].values()), color=list(summary["by_label"]), color_discrete_map=ui.LABEL_HEX,
                     labels={"x": "", "y": "Signs"}, title="Signs by label")
        pie.update_layout(showlegend=False)
        ui.style_fig(pie)
        left.plotly_chart(pie, use_container_width=True)
        hist = px.histogram(x=summary["scores"], nbins=20, range_x=[0, 1], labels={"x": "Detection score"}, title="How sure the model is", color_discrete_sequence=[ui.NAVY])
        hist.update_layout(yaxis_title="Detections")
        ui.style_fig(hist)
        right.plotly_chart(hist, use_container_width=True)
    else:
        st.write("No signs found, so there is nothing to chart.")
