from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import exports, ui
from src.dashboard.api import ApiError

ui.setup("Service", "Is the prediction service up, which model it holds and how fast it answers.", "🩺")
ui.sidebar_status()
cfg = ui.settings()
try:
    health, ready = ui.api().health(), ui.api().ready()
    ok = True
except ApiError as error:
    st.error(str(error))
    ok, health, ready = False, {}, {}
cols = st.columns(4)
ui.card(cols[0], "API", "up" if ok else "down", f"for {health.get('uptime_seconds', 0):.0f} s" if ok else "", ui.TEAL if ok else ui.ORANGE)
ui.card(cols[1], "Ready", "yes" if ready else "no", "a model is loaded" if ready else "no model loaded", ui.TEAL if ready else ui.ORANGE)
if ready:
    m = ready["model"]
    ui.card(cols[2], "Serving", f"v{m['version']}", m["registered_model"])
    ui.card(cols[3], "Alias", m["alias"], m["architecture"])
st.write("")
run = st.session_state.get("run")
if run:
    seconds = [r["seconds"] for r in run["results"] if r["ok"]]
    if seconds:
        st.markdown("#### Latency of your last run")
        st.line_chart(pd.DataFrame({"seconds per picture": seconds}))
        st.caption(f"mean {sum(seconds)/len(seconds):.2f} s · slowest {max(seconds):.2f} s")
st.markdown("#### Models the service can serve")
available = ui.api().models() if ok else {}
st.dataframe([{"Alias": alias, "Status": "loaded" if m.get("loaded") else "not available", "Registered model": m.get("registered_model", "–"),
               "Architecture": m.get("architecture", "–"), "Version": m.get("version", "–"), "Note": m.get("reason", "")}
              for alias, m in available.items()], hide_index=True, use_container_width=True)
if st.button("Reload models from the registry", help="Use after a new model is promoted. The service fetches the aliases again."):
    for alias, done in ui.api()._call("post", "/reload").items():
        if "error" in done:
            st.error(f"{alias}: {done['error']}")
        else:
            st.success(f"{alias}: loaded {done['architecture']} version {done['version']}")
st.markdown("#### Tools")
links = cfg["links"]
st.markdown("\n".join([
    f"- [API documentation]({links['api_docs']}): try the prediction service by hand",
    f"- [MLflow]({links['mlflow']}): experiments, runs and the model registry",
    f"- [Prefect]({links['prefect']}): pipeline runs, deployments and retraining approvals",
    f"- [Grafana]({links['grafana']}): live charts of the service and the model (user admin)",
    f"- [Prometheus]({links['prometheus']}): collected numbers and alert rules",
    f"- [Alertmanager]({links['alertmanager']}): alerts that are firing",
]))
st.caption("Grafana, Prometheus and Alertmanager run only when the monitoring group is started (scripts/start_all.ps1).")
