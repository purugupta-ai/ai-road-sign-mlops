from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import exports, ui

ui.setup("Model info", "Which model is serving, where it came from and what was measured before it was released.", "🧾")
ui.sidebar_status()
models = ui.need_api(ui.api().models)
for alias, m in models.items():
    if not m.get("loaded"):
        st.warning(f"**{alias}**: not available ({m.get('reason')})")
        continue
    info = ui.need_api(ui.api().model, alias)
    st.markdown(f"### {alias.capitalize()}  " + ui.pill("released" if alias == "production" else "candidate", ui.TEAL if alias == "production" else ui.SLATE), unsafe_allow_html=True)
    cols = st.columns(5)
    ui.card(cols[0], "Registered model", info["registered_model"].replace("road-sign-", ""), f"version {info['version']}")
    ui.card(cols[1], "Architecture", "1 · one detector" if info["architecture"] == "arch1" else "2 · detector + classifier", info["architecture"])
    ui.card(cols[2], "Operating confidence", f"{info['operating_confidence']:.2f}", "chosen on validation images")
    ui.card(cols[3], "Detector image size", f"{info.get('detector_imgsz') or '–'} px", "")
    ui.card(cols[4], "Registered", (info.get("registered_utc") or "–")[:10], f"run {info.get('training_run') or '–'}")
    st.write("")
    v, t = exports.flatten_metrics(info.get("validation")), exports.flatten_metrics(info.get("test"))
    c1, c2 = st.columns(2)
    c1.markdown("**Validation** (used to choose settings)")
    if v:
        c1.dataframe(pd.DataFrame(v), hide_index=True, use_container_width=True)
    else:
        c1.caption("no figures in the model card")
    c2.markdown("**Test** (checked once, never tuned on)")
    if t:
        c2.dataframe(pd.DataFrame(t), hide_index=True, use_container_width=True)
    else:
        c2.caption("not scored")
    with st.expander("Known caveats"):
        for c in info.get("caveats") or []:
            st.markdown(f"- {c}")
    with st.expander("Dataset behind this model"):
        ui.key_values(info.get("dataset"), "No dataset information in the model card.")
    st.divider()
