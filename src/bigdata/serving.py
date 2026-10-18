"""Read-side of the streaming pipeline, for the dashboard.

The streaming job writes small per-micro-batch Parquet files under the serving
directory (``batch_id=<n>/``). This module turns them into the frames the
dashboard shows. It never touches Spark, so the dashboard starts instantly and
works on a machine where only the files are visible.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.shared.paths import PROJECT_ROOT


def serving_root() -> Path:
    return Path(os.environ.get("SEPSIS_SERVING_DIR", PROJECT_ROOT / "data" / "lake" / "serving"))


def _read_dataset(path: Path) -> pd.DataFrame:
    if not path.is_dir() or not any(path.glob("batch_id=*/*.parquet")):
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if "batch_id" in frame:
        frame["batch_id"] = pd.to_numeric(frame["batch_id"].astype(str), errors="coerce")
    return frame


def load_scores(root: Path | None = None) -> pd.DataFrame:
    scores = _read_dataset((root or serving_root()) / "stream_scores")
    if scores.empty:
        return scores
    # A replayed micro-batch overwrites its own directory, so (patient, hour) is
    # unique by construction; keep the newest anyway in case of a partial write.
    scores = scores.sort_values("scored_at_ms").drop_duplicates(["patient_id", "ICULOS"], keep="last")
    return scores.sort_values(["scored_at_ms", "patient_id", "ICULOS"]).reset_index(drop=True)


def load_alerts(root: Path | None = None) -> pd.DataFrame:
    alerts = _read_dataset((root or serving_root()) / "stream_alerts")
    if alerts.empty:
        return alerts
    return alerts.sort_values("scored_at_ms", ascending=False).reset_index(drop=True)


def pipeline_status(scores: pd.DataFrame, alerts: pd.DataFrame, now_ms: int | None = None) -> dict[str, Any]:
    """Headline numbers for the status row."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    if scores.empty:
        return {"events_scored": 0, "patients": 0, "alerts": 0, "patients_alerting": 0,
                "latency_p50_ms": None, "latency_p95_ms": None, "last_update_age_s": None, "late_events": 0}
    latency = (scores["scored_at_ms"] - scores["ingest_ts_ms"]).astype(float)
    latest = scores.sort_values("ICULOS").groupby("patient_id").tail(1)
    return {
        "events_scored": int(len(scores)),
        "patients": int(scores["patient_id"].nunique()),
        "alerts": int(len(alerts)),
        "patients_alerting": int((latest["prediction"] == 1).sum()),
        "latency_p50_ms": float(np.percentile(latency, 50)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
        "last_update_age_s": round((now_ms - int(scores["scored_at_ms"].max())) / 1000, 1),
        "late_events": int(scores["late"].sum()) if "late" in scores else 0,
    }


def latest_per_patient(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: their most recent ICU hour, highest risk first."""
    if scores.empty:
        return scores
    latest = scores.sort_values("ICULOS").groupby("patient_id").tail(1)
    return latest.sort_values("risk_score", ascending=False).reset_index(drop=True)


def load_batch_reports(directory: Path | None = None) -> list[dict[str, Any]]:
    """Batch pipeline / benchmark reports, newest first."""
    directory = directory or PROJECT_ROOT / "reports" / "bigdata"
    reports = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "stages" in payload:
            payload["_file"] = path.name
            reports.append(payload)
    return sorted(reports, key=lambda r: r.get("generated_at", ""), reverse=True)
