"""Phase 2 model management: six-model comparison, champion, retraining history.

Reads only the aggregate result files written by the Phase 2 scripts under
reports/phase2/ (and MLflow aliases when the server is up). Nothing is hardcoded.
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2 import model_catalog  # noqa: E402
from src.phase2.config import tracking_uri  # noqa: E402

st.title(":material/model_training: Model management")
st.caption("Phase 2 — six algorithms trained on a snapshot exported from HDFS Gold, tracked in MLflow "
           f"(`{tracking_uri()}`), champion chosen on a patient-disjoint promotion cohort.")

comparison = model_catalog.report("model_comparison.json")
selection = model_catalog.champion_selection()
aliases = model_catalog.registry_aliases()
deployed = model_catalog.deployed()

with st.container(horizontal=True):
    champ = (selection or {}).get("champion_algorithm", "—")
    st.metric("Initial champion (cycle0)", champ, f"registered v{(selection or {}).get('registered_version', '—')}",
              delta_color="off", border=True)
    if "error" in aliases:
        st.metric("Registry champion now", "MLflow offline", delta_color="off", border=True)
    else:
        st.metric("Registry champion now", f"v{aliases.get('champion', '—')}",
                  f"previous v{aliases.get('previous_champion', '—')}", delta_color="off", border=True)
    st.metric("Deployed to streaming", f"v{deployed['registered_version']}" if deployed else "—",
              deployed["algorithm"] if deployed else "not deployed", delta_color="off", border=True)

if not comparison:
    st.info("No Phase 2 training results yet (`reports/phase2/model_comparison.json`).")
    st.stop()

rows = pd.DataFrame(comparison["rows"])
st.subheader("Six-model comparison (promotion cohort)")
st.caption(f"Snapshot `{comparison['snapshot_id']}` · evaluation: {comparison['evaluation_cohort']} · "
           f"thresholds chosen on: {comparison['threshold_cohort']} · AUPRC = {comparison['auprc_definition']}")
st.dataframe(rows[["algorithm", "val_AUPRC", "val_AUROC", "val_Utility", "val_Precision", "val_Recall", "val_F1",
                   "threshold", "train_seconds", "latency_ms_per_1k_rows", "execution_mode"]],
             hide_index=True, width="stretch")

metric = st.segmented_control("Metric", ["val_AUPRC", "val_AUROC", "val_Utility", "val_F1", "train_seconds"],
                              default="val_AUPRC")
chart = alt.Chart(rows).mark_bar().encode(
    x=alt.X(f"{metric}:Q", title=metric), y=alt.Y("algorithm:N", sort="-x", title=None),
    color=alt.condition(alt.datum.algorithm == champ, alt.value("#d62728"), alt.value("#4c78a8")),
    tooltip=["algorithm", metric])
st.altair_chart(chart.properties(height=220), width="stretch")

if selection:
    with st.expander("Champion selection decision"):
        st.json(selection)

holdout = model_catalog.report("holdout_evaluation.json")
if holdout:
    st.subheader("Frozen hold-out (evaluated once, after selection)")
    st.json(holdout.get("summary", holdout))

retraining = model_catalog.report("retraining_summary.json")
st.subheader("Retraining history")
if not retraining or not retraining.get("cycles"):
    st.caption("No retraining cycle has run yet.")
else:
    for cycle in retraining["cycles"]:
        with st.container(border=True):
            st.markdown(f"**{cycle['cycle_id']}** — {cycle.get('status')} · decision: **{cycle.get('decision', '—')}**")
            if cycle.get("comparison"):
                st.dataframe(pd.DataFrame(cycle["comparison"]), hide_index=True, width="stretch")
            if cycle.get("reasons"):
                st.caption("; ".join(cycle["reasons"]))
