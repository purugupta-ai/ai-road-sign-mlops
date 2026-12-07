from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.dashboard import monitoring_data as data
from src.dashboard import ui
from src.validation.common import resolve

ui.setup("Monitoring", "Is the model still seeing what it was validated on? Drift checks, retraining recommendations and the monitoring tools.", "📡")
ui.sidebar_status()
cfg = ui.settings()
folder = resolve(cfg["monitoring"]["dir"])
links = cfg["links"]

st.markdown(f"[Grafana: live charts]({links['grafana']}) · [Prometheus]({links['prometheus']}) · [Alertmanager: alerts]({links['alertmanager']}) · "
            f"[Prefect: approve or reject a retraining]({links['prefect']})")
latest = data.latest_report(folder)
if latest is None:
    st.info("No monitoring check has run yet. It runs daily from Prefect (deployment monitoring-check), or now with: python -m src.orchestration.monitoring_run")
    st.stop()
report, report_dir = latest
drift, decision, meta = report["drift"], report["decision"], report["reference"]

colors = {"ok": ui.TEAL, "warn": "#E0A100", "alert": ui.ORANGE, "insufficient_data": ui.SLATE}
label = {"ok": "No drift", "warn": "Warning", "alert": "Drift", "insufficient_data": "Too little data"}
cols = st.columns(4)
ui.card(cols[0], "Status", label[drift["status"]], f"checked {report_dir.name}", colors[drift["status"]])
ui.card(cols[1], "Features drifted", f"{drift['share_drifted']:.0%}", ", ".join(drift["drifted"]) or "none")
ui.card(cols[2], "Pictures in the window", str(drift["n_current"]), f"reference: {drift['n_reference']} validation pictures")
ui.card(cols[3], "Retraining", "recommended" if decision["recommend_retrain"] else "not needed",
        decision["status"].replace("_", " "), ui.ORANGE if decision["recommend_retrain"] else ui.TEAL)
st.write("")

if decision["recommend_retrain"]:
    st.warning("Retraining is recommended: " + "; ".join(decision["reasons"]) + ". Nothing is retrained until you approve it in the paused monitoring run in Prefect.")
if drift["status"] == "insufficient_data":
    st.info(drift["reason"])

tab_features, tab_history, tab_evidently, tab_decisions = st.tabs(["Features", "History", "Evidently report", "Decisions"])
with tab_features:
    rows = [{"feature": n, "test": f["test"], "reference mean": f.get("reference_mean"), "current mean": f.get("current_mean"), "PSI": f.get("psi"),
             "p-value": f.get("p_value"), "result": f["status"]} for n, f in drift["features"].items()]
    if rows:
        frame = pd.DataFrame(rows)
        psi = frame.dropna(subset=["PSI"])
        fig = go.Figure(go.Bar(x=psi["feature"], y=psi["PSI"], marker_color=[ui.ORANGE if v >= 0.2 else ui.TEAL for v in psi["PSI"]]))
        fig.add_hline(y=0.2, line_dash="dash", line_color=ui.ORANGE, annotation_text="large shift")
        fig.update_layout(title="How far each feature moved (PSI)", yaxis_title="PSI")
        st.plotly_chart(ui.style_fig(fig), use_container_width=True)
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.caption("PSI under 0.1: same. 0.1 to 0.2: small shift. Above 0.2: large shift. A feature counts as drifted only when the shift is large and not by chance.")
    if drift["service"]:
        st.markdown("**Service checks**")
        st.dataframe([{"check": n, "value": s["value"], "limit": s["limit"], "result": s["status"]} for n, s in drift["service"].items()], hide_index=True, use_container_width=True)
with tab_history:
    rows = data.history(folder)
    if len(rows) > 1:
        frame = pd.DataFrame(rows)
        fig = go.Figure(go.Scatter(x=frame["checked"], y=frame["share_drifted"], mode="lines+markers", line_color=ui.NAVY))
        fig.update_layout(title="Share of features drifted, check by check", yaxis_tickformat=".0%")
        st.plotly_chart(ui.style_fig(fig), use_container_width=True)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
with tab_evidently:
    html = report_dir / "evidently_drift.html"
    if html.is_file():
        if st.checkbox("Show the Evidently report here (a large page)"):
            components.html(html.read_text(encoding="utf-8"), height=900, scrolling=True)
        st.caption(f"File: {html}")
    else:
        st.info("No Evidently report for this check (it needs enough pictures in the window).")
with tab_decisions:
    rows = data.decisions(folder)
    if rows:
        st.dataframe([{"file": r["file"], "created": r["created_utc"], "status": r["status"], "decided by": r.get("decided_by"), "reasons": "; ".join(r["reasons"])}
                      for r in rows], hide_index=True, use_container_width=True)
    else:
        st.caption("No retraining recommendation so far.")
