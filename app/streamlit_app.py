"""Streamlit entry point."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.loader import ModelLoader
from src.shared.paths import PROJECT_ROOT

st.set_page_config(
    page_title="Sepsis Early Warning | ICU",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F0F7FB !important;
    }
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #C5DFF0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### :material/monitor_heart: Sepsis Early Warning")

    loader = ModelLoader()
    manifest = loader.get_manifest_info()
    active_pipeline = (manifest or {}).get("pipeline") or "unknown"
    st.caption(f"ICU sepsis risk scoring · PhysioNet 2019 · `{active_pipeline}` pipeline")
    artifact_ok = False
    artifact_error = loader.last_error

    if manifest:
        try:
            loader.get_artifact()
            artifact_ok = True
        except Exception:
            artifact_error = loader.last_error

    with st.container(border=True):
        st.markdown("**Patient-prediction model (Sepsyd)**")
        if artifact_ok and manifest:
            st.badge("Ready", icon=":material/check_circle:", color="green")
            st.metric("Sepsyd model version", manifest.get("model_version", "—"))
            st.metric("Sepsyd threshold", manifest.get("threshold", "—"))
            st.caption("Used by Patient prediction / Unit watchlist only. The streaming pipeline serves the "
                       "MLflow champion (see Real-time pipeline / Model management).")
            st.caption(f"Pipeline: `{manifest.get('pipeline', '—')}`")
            st.caption(f"Updated: {manifest.get('updated_at', '—')}")
        elif manifest:
            st.badge("Load failed", icon=":material/error:", color="red")
            if artifact_error:
                st.error(artifact_error)
        else:
            st.badge("Unavailable", icon=":material/warning:", color="orange")
            if artifact_error:
                st.caption(artifact_error)

    st.divider()
    st.markdown("**About**")
    st.markdown(
        "Hourly ICU vitals and labs are scored with the gradient-boosted model "
        f"served by the `{active_pipeline}` pipeline. Upload one patient file per run."
    )
    st.caption(
        ":material/info: Research and decision-support only — not a regulated "
        "medical device."
    )
    st.caption(f"Project: `{PROJECT_ROOT.name}`")

pages = {
    "Clinical workflow": [
        st.Page(
            "pages/1_predict.py",
            title="Patient prediction",
            icon=":material/person_search:",
            default=True,
        ),
        st.Page(
            "pages/2_unit_watchlist.py",
            title="Unit watchlist",
            icon=":material/groups:",
        ),
    ],
    "Operations": [
        st.Page(
            "pages/3_model_monitoring.py",
            title="Model monitoring",
            icon=":material/monitoring:",
        ),
    ],
    "Big Data pipeline": [
        st.Page(
            "pages/4_realtime_pipeline.py",
            title="Real-time pipeline",
            icon=":material/stream:",
        ),
        st.Page(
            "pages/5_model_management.py",
            title="Model management",
            icon=":material/model_training:",
        ),
    ],
}

pg = st.navigation(pages)
pg.run()
