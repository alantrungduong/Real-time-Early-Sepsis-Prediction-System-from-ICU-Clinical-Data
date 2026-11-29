"""Real-time Big Data pipeline: streamed ICU events, risk scores and alerts."""

import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bigdata import serving
from src.phase2 import model_catalog

st.title(":material/stream: Real-time pipeline")
st.warning(
    "**Research prototype — not a clinical diagnostic tool.** Scores come from a model "
    "trained on the retrospective PhysioNet/CinC 2019 corpus and replayed as a simulated "
    "bedside feed. They must not be used for patient care.",
    icon=":material/science:",
)
st.caption(
    "Kafka → Spark Structured Streaming (per-patient state) → Bronze / Silver / Gold → "
    "served model → alerts. This page reads the serving copy the "
    f"streaming job writes to `{serving.serving_root()}`."
)

with st.container(border=True):
    st.markdown("**Models**")
    deployed = model_catalog.deployed()
    aliases = model_catalog.registry_aliases()
    ref = model_catalog.reference_baseline()
    with st.container(horizontal=True):
        if deployed:
            st.metric("Deployed (streaming)", f"{deployed['algorithm']} v{deployed['registered_version']}",
                      f"threshold {deployed['threshold']:.3f}", delta_color="off", border=True)
        else:
            st.metric("Deployed (streaming)", "none yet", "run the Phase 2 streaming job", delta_color="off",
                      border=True)
        if "error" in aliases:
            st.metric("MLflow champion", "registry offline", delta_color="off", border=True)
        else:
            st.metric("MLflow champion", f"v{aliases.get('champion', '—')}",
                      f"previous v{aliases.get('previous_champion', '—')}", delta_color="off", border=True)
        st.metric("Phase 1 reference", ref["version"], f"threshold {ref['threshold']}", delta_color="off", border=True)
    st.caption("The deployed version is the one the streaming job loaded and validated; the MLflow champion "
               "alias can move ahead of it until the job is restarted. Sepsyd v1 (Patient prediction page) "
               "is a separate, third-party model.")

auto = st.toggle("Auto-refresh every 5 s", value=True)


@st.fragment(run_every=5 if auto else None)
def live_view() -> None:
    scores = serving.load_scores()
    alerts = serving.load_alerts()
    status = serving.pipeline_status(scores, alerts)

    if scores.empty:
        st.info(
            "No streamed events yet. Start the stack and the producer (see "
            "`docs/RUNBOOK_BIGDATA.md`), or run the local demo:\n\n"
            "`python scripts/bigdata/demo_local_stream.py`",
            icon=":material/hourglass_empty:",
        )
        return

    age = status["last_update_age_s"]
    with st.container(horizontal=True):
        st.metric("Events scored", f"{status['events_scored']:,}", border=True)
        st.metric("Patients streamed", status["patients"], border=True)
        st.metric("Alerts raised", status["alerts"], border=True)
        st.metric("Patients above threshold now", status["patients_alerting"], border=True)
        st.metric("Ingest → score p50", f"{status['latency_p50_ms'] / 1000:.1f} s",
                  f"p95 {status['latency_p95_ms'] / 1000:.1f} s", delta_color="off", border=True)
        st.metric("Last update", f"{age:.0f} s ago" if age is not None else "—",
                  f"{status['late_events']} late events", delta_color="off", border=True)

    alerts_tab, events_tab, patient_tab = st.tabs(
        [":material/notifications_active: Alerts", ":material/list: Incoming events",
         ":material/show_chart: Patient timeline"]
    )

    with alerts_tab:
        if alerts.empty:
            st.caption("No patient has crossed the alert threshold yet.")
        else:
            shown = alerts.head(200).copy()
            shown["raised"] = pd.to_datetime(shown["scored_at_ms"], unit="ms", utc=True).dt.strftime("%H:%M:%S")
            st.dataframe(
                shown[["raised", "patient_id", "ICULOS", "risk_score", "model_version"]],
                hide_index=True, width="stretch",
                column_config={"risk_score": st.column_config.ProgressColumn(
                    "Risk", min_value=0.0, max_value=1.0, format="%.2f")},
            )
        st.markdown("**Current risk, by patient**")
        latest = serving.latest_per_patient(scores).head(50)
        st.dataframe(
            latest[["patient_id", "ICULOS", "risk_score", "prediction", "HR", "O2Sat", "Temp", "SBP", "Resp"]],
            hide_index=True, width="stretch",
            column_config={"risk_score": st.column_config.ProgressColumn(
                "Risk", min_value=0.0, max_value=1.0, format="%.2f")},
        )

    with events_tab:
        recent = scores.sort_values("scored_at_ms", ascending=False).head(300).copy()
        recent["scored"] = pd.to_datetime(recent["scored_at_ms"], unit="ms", utc=True).dt.strftime("%H:%M:%S")
        st.dataframe(
            recent[["scored", "batch_id", "patient_id", "ICULOS", "HR", "O2Sat", "Temp", "SBP", "Resp",
                    "risk_score", "prediction", "late"]],
            hide_index=True, width="stretch",
        )
        per_batch = scores.groupby("batch_id").agg(events=("patient_id", "size")).reset_index()
        st.altair_chart(
            alt.Chart(per_batch).mark_bar().encode(
                x=alt.X("batch_id:O", title="Micro-batch"), y=alt.Y("events:Q", title="Events scored")
            ).properties(height=180),
            width="stretch",
        )

    with patient_tab:
        patients = serving.latest_per_patient(scores)["patient_id"].tolist()
        chosen = st.selectbox("Patient", patients, index=0)
        timeline = scores[scores["patient_id"] == chosen].sort_values("ICULOS")
        served_by = str(timeline["model_version"].iloc[-1]) if "model_version" in timeline and len(timeline) else None
        threshold, threshold_source = model_catalog.threshold_for(served_by)
        base = alt.Chart(timeline).encode(x=alt.X("ICULOS:Q", title="ICU hour (ICULOS)"))
        risk = base.mark_line(point=True).encode(
            y=alt.Y("risk_score:Q", title="Risk score", scale=alt.Scale(domain=[0, 1])),
            tooltip=["ICULOS", "risk_score", "HR", "Resp", "SBP", "Temp"],
        )
        rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart((risk + rule).properties(height=260), width="stretch")
        st.caption(f"Dashed line: decision threshold {threshold:.3f} of {threshold_source} "
                   f"(scores served by `{served_by}`). Labels never travel on the vitals stream; "
                   "they arrive later on `icu.outcomes` for retraining only.")


live_view()

st.divider()
st.subheader(":material/fact_check: Batch pipeline evidence")
reports = serving.load_batch_reports()
if not reports:
    st.caption("No batch pipeline reports yet (`reports/bigdata/`).")
else:
    labels = [f"{r['label']} — {r.get('environment', {}).get('spark_master', '?')}" for r in reports]
    picked = reports[st.selectbox("Run", range(len(reports)), format_func=lambda i: labels[i])]
    stages = pd.DataFrame(picked["stages"])
    cols = [c for c in ["stage", "seconds", "rows", "rows_per_sec", "peak_tree_rss_gib"] if c in stages]
    st.dataframe(stages[cols], hide_index=True, width="stretch")
    if "reproduces_frozen_metrics_exactly" in picked:
        ok = picked["reproduces_frozen_metrics_exactly"]
        full = picked["holdout_metrics"]["Full"]
        st.markdown(
            f"Hold-out: AUROC **{full['AUROC']:.4f}**, AUPRC **{full['AUPRC']:.4f}**, "
            f"Utility **{full['Utility']:.4f}** — "
            + ("reproduces the frozen Pandas metrics exactly." if ok else "**differs from the frozen metrics.**")
        )
    executors = picked.get("executors") or {}
    if executors.get("n_worker_executors"):
        st.caption(f"Distributed: {executors['n_worker_executors']} worker executors ran "
                   f"{executors['worker_tasks']} tasks (Spark REST API).")
    else:
        st.caption(f"Run mode: `{executors.get('master', '?')}` — no worker executors (local mode).")
