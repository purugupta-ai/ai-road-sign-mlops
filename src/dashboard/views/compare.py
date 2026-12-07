from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import exports, report, ui
from src.dashboard.api import ApiError

ui.setup("Compare models", "The same picture through two models, side by side, with the signs they disagree on.", "⚖️")
ui.sidebar_status()
models = ui.need_api(ui.api().models)
loaded = [a for a, m in models.items() if m.get("loaded")]
if len(loaded) < 2:
    st.info("Two models are needed. The service has: " + ", ".join(loaded or ["none"]) + ". Register a challenger in the registry and press Reload on the Service page.")
    st.stop()

c1, c2 = st.columns(2)
a_alias = c1.selectbox("Model A", loaded, 0)
b_alias = c2.selectbox("Model B", loaded, 1)
shared = st.checkbox("Use the same confidence for both models", False,
                     help="Off: each model uses its own operating confidence, chosen on validation images (the fair comparison of the models as released). "
                          "On: both use the value below, which compares what they find at the same strictness.")
conf = st.slider("Confidence for both models", 0.05, 0.95, 0.40, 0.01, disabled=not shared,
                 help="Lower finds more (and more doubtful) signs; higher finds fewer but surer ones.")
conf = conf if shared else None
f = st.file_uploader("One picture", type=["jpg", "jpeg", "png", "webp", "bmp"])
if not f:
    st.info("Upload one picture. Both models predict it, and the signs they disagree on are listed below the images.")
    st.stop()
data = f.getvalue()
try:
    ra = ui.api().predict(data, f.name, f.type or exports.content_type(f.name), a_alias, conf)
    rb = ui.api().predict(data, f.name, f.type or exports.content_type(f.name), b_alias, conf)
except ApiError as error:
    st.error(str(error))
    st.stop()

d1, d2 = st.columns(2)
for column, alias, r in ((d1, a_alias, ra), (d2, b_alias, rb)):
    m = r["model"]
    box = column.container(border=True)
    box.image(exports.annotated_png(data, r["detections"]), use_container_width=True)
    box.markdown(f"**{alias}** · {m['registered_model']} v{m['version']} · {r['count']} signs · {r['seconds']:.2f} s · confidence {r['confidence_used']:.2f}")

match = exports.match_detections(ra["detections"], rb["detections"])
cols = st.columns(4)
ui.card(cols[0], "Agree", str(len(match["agree"])), "same sign, same label", ui.TEAL)
ui.card(cols[1], "Different label", str(len(match["label_differs"])), "same sign, other label", ui.ORANGE)
ui.card(cols[2], f"Only {a_alias}", str(len(match["only_a"])), "found by A only")
ui.card(cols[3], f"Only {b_alias}", str(len(match["only_b"])), "found by B only")
rows = ([{"result": "label differs", f"{a_alias}": f"{x['a']['label']} {x['a']['score']:.2f}", f"{b_alias}": f"{x['b']['label']} {x['b']['score']:.2f}"} for x in match["label_differs"]]
        + [{"result": f"only {a_alias}", a_alias: f"{d['label']} {d['score']:.2f}", b_alias: ""} for d in match["only_a"]]
        + [{"result": f"only {b_alias}", a_alias: "", b_alias: f"{d['label']} {d['score']:.2f}"} for d in match["only_b"]])
st.write("")
if rows:
    st.markdown("##### Where they differ")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Signs the models disagree on are the ones worth a human look.")
else:
    st.success("The two models give the same answer on this picture.")

st.write("")
caveats = ui.need_api(ui.api().model, a_alias).get("caveats")
st.download_button("📄 Download PDF report", report.build_compare_pdf(f.name, data, a_alias, ra, b_alias, rb, match, conf, caveats), "road_sign_model_comparison.pdf",
                   "application/pdf", type="primary", help="Both annotated pictures side by side, how much the models agree and every detection of each.")
