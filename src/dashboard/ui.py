"""Shared look and small widgets for every page."""
from __future__ import annotations

import streamlit as st

from src.dashboard.api import ApiClient, ApiError, load_settings

NAVY, TEAL, ORANGE, SLATE, MIST = "#0F1F3D", "#1D9E75", "#D85A30", "#5B6B86", "#E6ECF5"
LABEL_HEX = {"Reflective": TEAL, "Non-Reflective": ORANGE}

CSS = f"""
<style>
#MainMenu, footer, .stAppDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"], [data-testid="stToolbarActions"] {{ visibility: hidden; display: none; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stExpandSidebarButton"] {{ visibility: visible; display: flex; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }}
html, body, [class*="css"] {{ font-family: "Segoe UI", "Inter", system-ui, sans-serif; }}
h2, h3, h4, h5 {{ color: {NAVY}; letter-spacing: -0.01em; }}
.rs-hero {{ background: linear-gradient(115deg, {NAVY} 0%, #17345E 60%, #1D5C6B 100%); color: #fff; padding: 1.3rem 1.7rem; border-radius: 16px;
  margin-bottom: 1.3rem; box-shadow: 0 6px 20px rgba(15,31,61,.18); display: flex; align-items: center; gap: 1.1rem; }}
.rs-hero .badge {{ width: 52px; height: 52px; border-radius: 14px; background: rgba(255,255,255,.12); display: flex; align-items: center; justify-content: center; font-size: 1.7rem; flex: none; }}
.rs-hero h1 {{ color: #fff; font-size: 1.55rem; font-weight: 650; margin: 0; padding: 0; line-height: 1.2; }}
.rs-hero p {{ color: #BFD0E8; margin: .3rem 0 0 0; font-size: .95rem; }}
.rs-card {{ background: #fff; border: 1px solid {MIST}; border-left: 4px solid var(--accent, {NAVY}); border-radius: 12px; padding: .75rem 1rem;
  box-shadow: 0 1px 3px rgba(15,31,61,.06); }}
.rs-card .k {{ color: {SLATE}; font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
.rs-card .v {{ color: {NAVY}; font-size: 1.65rem; font-weight: 700; line-height: 1.3; }}
.rs-card .s {{ color: {SLATE}; font-size: .8rem; }}
.rs-pill {{ display: inline-block; padding: .12rem .65rem; border-radius: 999px; color: #fff; font-size: .76rem; font-weight: 600; }}
.rs-step {{ background: #fff; border: 1px solid {MIST}; border-radius: 14px; padding: 1rem 1.2rem; height: 100%; box-shadow: 0 1px 3px rgba(15,31,61,.05); }}
.rs-step .n {{ width: 28px; height: 28px; border-radius: 50%; background: {TEAL}; color: #fff; display: inline-flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: .4rem; }}
.rs-step b {{ color: {NAVY}; display: block; margin-bottom: .15rem; }}
.rs-step span {{ color: {SLATE}; font-size: .88rem; }}
.rs-note {{ color: {SLATE}; font-size: .84rem; margin: -.3rem 0 .8rem 0; }}
.rs-brand {{ display: flex; align-items: center; gap: .6rem; margin-bottom: .6rem; }}
.rs-brand .logo {{ width: 38px; height: 38px; border-radius: 10px; background: linear-gradient(135deg, {TEAL}, #137A5A); color: #fff; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; }}
.rs-brand b {{ color: {NAVY}; font-size: 1.02rem; line-height: 1.1; display: block; }}
.rs-brand small {{ color: {SLATE}; font-size: .74rem; }}
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {MIST}; }}
[data-testid="stSidebar"] h3 {{ font-size: .95rem; text-transform: uppercase; letter-spacing: .05em; color: {SLATE}; }}
[data-testid="stFileUploader"] section {{ border: 2px dashed {TEAL}; background: #F0FAF6; border-radius: 14px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; background: #fff; border-color: {MIST}; box-shadow: 0 1px 3px rgba(15,31,61,.05); }}
[data-testid="stTabs"] button[role="tab"] {{ font-weight: 600; color: {SLATE}; }}
[data-testid="stTabs"] button[aria-selected="true"] {{ color: {NAVY}; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 10px; font-weight: 600; border: 1px solid {MIST}; }}
.stButton > button[kind="primary"] {{ background: {TEAL}; border-color: {TEAL}; color: #fff; box-shadow: 0 2px 8px rgba(29,158,117,.35); }}
.stButton > button[kind="primary"]:hover {{ background: #178562; border-color: #178562; }}
.stDownloadButton > button:hover {{ border-color: {TEAL}; color: {TEAL}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {MIST}; border-radius: 10px; overflow: hidden; }}
[data-testid="stImage"] img {{ border-radius: 10px; }}
</style>
"""


def style_fig(fig, height: int = 340):
    """One look for every chart: transparent background, the dashboard font, light grid."""
    fig.update_layout(height=height, margin=dict(t=50, b=20, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Segoe UI, Inter, sans-serif", color=NAVY), title_font=dict(size=15))
    fig.update_xaxes(showgrid=False, linecolor=MIST)
    fig.update_yaxes(gridcolor=MIST, zeroline=False)
    return fig


def setup(title: str, subtitle: str, icon: str = "🛑") -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="rs-hero"><div class="badge">{icon}</div><div><h1>{title}</h1><p>{subtitle}</p></div></div>', unsafe_allow_html=True)


def card(column, key: str, value: str, sub: str = "", color: str | None = None) -> None:
    accent = color or NAVY
    column.markdown(f'<div class="rs-card" style="--accent:{accent}"><div class="k">{key}</div><div class="v" style="color:{color or NAVY}">{value}</div>'
                    f'<div class="s">{sub or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return f'<span class="rs-pill" style="background:{color}">{text}</span>'


def settings() -> dict:
    if "settings" not in st.session_state:
        st.session_state["settings"] = load_settings()
    return st.session_state["settings"]


def api() -> ApiClient:
    """The client for this browser session (the sidebar can change the address and key)."""
    if "api" not in st.session_state:
        st.session_state["api"] = ApiClient.from_settings(settings())
    return st.session_state["api"]


def need_api(call, *args, **kwargs):
    """Run an API call; on failure show the reason and stop the page (instead of a stack trace)."""
    try:
        return call(*args, **kwargs)
    except ApiError as error:
        st.error(str(error))
        st.stop()


def sidebar_status() -> None:
    with st.sidebar:
        st.markdown('<div class="rs-brand"><div class="logo">🛑</div><div><b>Road-sign reflectivity</b><small>Inspection assistant</small></div></div>', unsafe_allow_html=True)
        try:
            ready = api().ready()
            m = ready["model"]
            st.markdown(pill("API ready", TEAL), unsafe_allow_html=True)
            st.caption(f"Serving **{m['registered_model']}** v{m['version']} ({m['architecture']})")
        except ApiError as error:
            st.markdown(pill("API not ready", ORANGE), unsafe_allow_html=True)
            st.caption(str(error))
        with st.expander("Connection"):
            url = st.text_input("API address", api().base)
            key = st.text_input("API key (only if the service asks for one)", api().key, type="password")
            if (url, key) != (api().base, api().key):
                st.session_state["api"] = ApiClient(url, key, settings()["api"]["timeout_seconds"])
                st.rerun()


def key_values(data: dict | None, empty: str = "Nothing recorded.") -> None:
    """A dictionary as a tidy two-column table (instead of raw JSON)."""
    from src.dashboard import exports
    rows = exports.flatten_dict(data)
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.caption(empty)
