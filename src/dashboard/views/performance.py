from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import exports, ui

ui.setup("Performance", "Validation and test scores of the released models, read from their model cards in the registry.", "📈")
ui.sidebar_status()
models = ui.need_api(ui.api().models)
rows = []
for alias, m in models.items():
    if not m.get("loaded"):
        continue
    info = ui.need_api(ui.api().model, alias)
    for split in ("validation", "test"):
        for r in exports.flatten_metrics(info.get(split)):
            rows.append({"model": f"{alias} ({info['architecture']} v{info['version']})", "split": split, **r})
if not rows:
    st.info("The model cards carry no scores yet.")
    st.stop()
frame = pd.DataFrame(rows)
split = st.radio("Split", ["validation", "test"], horizontal=True, help="Validation was used to choose settings. Test was scored once and is the honest estimate, but it is small.")
metric_names = [m for m in frame["metric"].unique() if m in set(frame[frame["split"] == split]["metric"])]
chosen = st.multiselect("Metrics", metric_names, default=[m for m in ("precision", "recall", "f1") if m in metric_names] or metric_names[:4])
fig = go.Figure()
colors = [ui.TEAL, ui.NAVY, ui.ORANGE, ui.SLATE]
for i, (model, part) in enumerate(frame[(frame["split"] == split) & frame["metric"].isin(chosen)].groupby("model")):
    fig.add_bar(name=model, x=part["metric"], y=part["value"], marker_color=colors[i % len(colors)],
                error_y=dict(type="data", array=part["std"].fillna(0)))
fig.update_layout(barmode="group", yaxis_range=[0, 1], legend_orientation="h", legend_y=-0.2)
ui.style_fig(fig, 420)
st.plotly_chart(fig, use_container_width=True)
st.caption("Bars show the mean over the training seeds; the thin line is the spread between seeds. The test split has only 58 Non-Reflective objects, so differences under about 10 points are not evidence.")
st.dataframe(frame[frame["split"] == split].pivot_table(index="metric", columns="model", values="value").round(3), use_container_width=True)
