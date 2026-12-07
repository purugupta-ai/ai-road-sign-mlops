"""Road-sign reflectivity dashboard.   python -m src.dashboard.run   (or: streamlit run src/dashboard/app.py)"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Road-sign reflectivity", page_icon="🛑", layout="wide")
here = Path(__file__).parent / "views"
pages = [st.Page(str(here / "detect.py"), title="Detect", icon="🔎", default=True),
         st.Page(str(here / "compare.py"), title="Compare models", icon="⚖️"),
         st.Page(str(here / "model_info.py"), title="Model info", icon="🧾"),
         st.Page(str(here / "performance.py"), title="Performance", icon="📈"),
         st.Page(str(here / "data_limits.py"), title="Data and limits", icon="📚"),
         st.Page(str(here / "monitoring.py"), title="Monitoring", icon="📡"),
         st.Page(str(here / "service.py"), title="Service", icon="🩺")]
st.navigation(pages).run()
