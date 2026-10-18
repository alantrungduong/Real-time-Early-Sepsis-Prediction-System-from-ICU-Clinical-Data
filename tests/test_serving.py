"""The dashboard's read path over the streaming job's serving files."""

from __future__ import annotations

import pandas as pd

from src.bigdata import serving


def _write_batch(root, batch_id: int, rows: list[dict], name: str = "stream_scores") -> None:
    directory = root / name / f"batch_id={batch_id}"
    directory.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(directory / "part-0.parquet", index=False)
    (directory / "_SUCCESS").write_text("")  # Spark marker files must be ignored


def _row(pid: str, hour: int, risk: float, scored: int, ingest: int, prediction: int = 0, late: int = 0) -> dict:
    return {"patient_id": pid, "ICULOS": hour, "risk_score": risk, "prediction": prediction, "alert": 0,
            "late": late, "scored_at_ms": scored, "ingest_ts_ms": ingest, "HR": 80.0, "O2Sat": 97.0,
            "Temp": 37.0, "SBP": 120.0, "Resp": 18.0, "SepsisLabel": 0, "model_version": "m", "n_history": hour}


def test_empty_serving_directory_is_not_an_error(tmp_path) -> None:
    assert serving.load_scores(tmp_path).empty
    status = serving.pipeline_status(pd.DataFrame(), pd.DataFrame())
    assert status["events_scored"] == 0


def test_status_and_latest_per_patient(tmp_path) -> None:
    _write_batch(tmp_path, 0, [_row("p1", 1, 0.1, 1_000, 500), _row("p2", 1, 0.2, 1_000, 900)])
    _write_batch(tmp_path, 1, [_row("p1", 2, 0.8, 2_000, 1_500, prediction=1), _row("p2", 3, 0.3, 2_000, 1_000, late=0)])
    alerts_dir = tmp_path / "stream_alerts" / "batch_id=1"
    alerts_dir.mkdir(parents=True)
    pd.DataFrame([{"patient_id": "p1", "ICULOS": 2, "risk_score": 0.8, "model_version": "m",
                   "scored_at_ms": 2_000, "ingest_ts_ms": 1_500}]).to_parquet(alerts_dir / "a.parquet")

    scores = serving.load_scores(tmp_path)
    alerts = serving.load_alerts(tmp_path)
    status = serving.pipeline_status(scores, alerts, now_ms=5_000)
    assert status["events_scored"] == 4 and status["patients"] == 2
    assert status["alerts"] == 1 and status["patients_alerting"] == 1
    assert status["latency_p50_ms"] == 500.0  # latencies 500, 100, 500, 1000 ms
    assert status["last_update_age_s"] == 3.0
    latest = serving.latest_per_patient(scores)
    assert latest["patient_id"].tolist() == ["p1", "p2"]
    assert latest["ICULOS"].tolist() == [2, 3]
