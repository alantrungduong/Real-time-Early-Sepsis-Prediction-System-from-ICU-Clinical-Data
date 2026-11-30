"""Phase 2 unit tests: split integrity, leakage gates, serving contract, selection, replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Locally built model artifacts (git-ignored; rebuilt by the Phase 1 / Phase 2 preparation steps).
REFERENCE = ROOT / "artifacts/models/reference_baseline_v1"
needs_reference = pytest.mark.skipif(
    not (REFERENCE / "preprocessor.json").is_file(),
    reason="reference_baseline_v1 not built locally (docs/REFERENCE_BASELINE_V1.md)")


# ------------------------------------------------------------------ split
def _toy_table(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ids = [f"p{i:06d}" if i < n // 2 else f"p{100000 + i:06d}" for i in range(n)]
    return pd.DataFrame({
        "patient_id": ids, "source": ["A" if i < n // 2 else "B" for i in range(n)],
        "ever_septic": (rng.random(n) < 0.1).astype(int), "n_hours": rng.integers(8, 60, n),
        "split": np.where(rng.random(n) < 0.2, "holdout", "development"),
    })


def test_phase2_split_is_deterministic_disjoint_and_keeps_holdout():
    from src.phase2.splits import HOLDOUT, assign_phase2, assignment_hash

    table = _toy_table()
    a, b = assign_phase2(table), assign_phase2(table.sample(frac=1.0, random_state=3))
    assert assignment_hash(a) == assignment_hash(b)  # row-order independent
    assert a["patient_id"].is_unique  # one cohort per patient
    assert set(a.loc[a["p2_cohort"] == HOLDOUT, "patient_id"]) == set(table.loc[table["split"] == HOLDOUT, "patient_id"])
    assert set(a["p2_cohort"]) <= {"holdout", "train", "calibration", "promotion", "replay_w1", "replay_w2"}


def test_real_phase2_split_matches_holdout_v1_if_present():
    from src.phase2.config import SPLIT_DIR

    path = SPLIT_DIR / "phase2_sim_v1_patients.csv"
    if not path.is_file():
        pytest.skip("Phase 2 split not built on this machine")
    from src.phase2.splits import load_phase2_split

    frame, meta = load_phase2_split()
    holdout_v1 = pd.read_csv(ROOT / "artifacts/splits/holdout_v1_patients.csv", dtype={"patient_id": str})
    assert set(frame.loc[frame["p2_cohort"] == "holdout", "patient_id"]) == set(
        holdout_v1.loc[holdout_v1["split"] == "holdout", "patient_id"])
    assert meta["cohorts"]["holdout"]["patients"] == 8067


def test_subsample_is_deterministic():
    from src.phase2.splits import deterministic_subsample

    ids = [f"p{i:06d}" for i in range(1000)]
    assert deterministic_subsample(ids, 50, 1, "x") == deterministic_subsample(list(reversed(ids)), 50, 1, "x")


# ------------------------------------------------------------------ outcomes gate
def _outcome(pid="p000010", hours=3, delay=6, complete=True):
    return {"patient_id": pid, "outcome_id": f"{pid}:final", "episode_complete": complete, "n_hours": hours,
            "labels": [[h + 1, 0] for h in range(hours)], "ever_septic": 0,
            "sim_discharge_time": "2026-01-01T10:00:00+00:00",
            "sim_release_time": f"2026-01-01T{10 + delay:02d}:00:00+00:00", "label_delay_hours": 6}


def test_outcome_gate_rejects_non_replay_incomplete_and_early():
    from src.phase2.outcomes import validate

    cohorts = {"p000010": "replay_w1", "p000011": "holdout", "p000012": "promotion"}
    assert validate(_outcome(), cohorts) == []
    assert validate(_outcome("p000011"), cohorts)  # hold-out contamination
    assert validate(_outcome("p000012"), cohorts)  # validation contamination
    assert validate(_outcome(complete=False), cohorts)  # incomplete episode
    assert validate(_outcome(delay=2), cohorts)  # released before discharge + delay
    bad = _outcome()
    bad["n_hours"] = 5
    assert validate(bad, cohorts)  # incomplete history


def test_replay_schedule_never_puts_labels_on_vitals_and_releases_after_discharge():
    from scripts.bigdata.stream_producer import replay_schedule

    timelines = {
        pid: [{"patient_id": pid, "ICULOS": float(h + 1), "HR": 80.0, "SepsisLabel": int(h >= 3)} for h in range(5)]
        for pid in ("p000001", "p000002", "p000003")
    }
    events = list(replay_schedule(timelines, admissions_per_hour=1, label_delay_hours=6, seed=7))
    vitals = [e for e in events if e[1] == "vitals"]
    outcomes = [e for e in events if e[1] == "outcome"]
    assert all("SepsisLabel" not in payload for _, _, payload, _ in vitals)
    assert len(vitals) == 15 and len(outcomes) == 3
    last_vital_hour = {}
    for hour, _, payload, _ in vitals:
        last_vital_hour[payload["patient_id"]] = max(last_vital_hour.get(payload["patient_id"], -1), hour)
    for hour, _, payload, _ in outcomes:
        assert hour == last_vital_hour[payload["patient_id"]] + 6
    # per-patient ICU order preserved
    for pid in timelines:
        seq = [p["ICULOS"] for _, _, p, _ in vitals if p["patient_id"] == pid]
        assert seq == sorted(seq)


# ------------------------------------------------------------------ serving contract
@pytest.fixture()
def tiny_bundle(tmp_path):
    from sklearn.linear_model import LogisticRegression

    from src.phase2.serving import write_bundle

    pre_dir = ROOT / "artifacts/phase2/preprocessor/p2_preproc_v1"
    if not (pre_dir / "preprocessor.json").is_file():
        if not (REFERENCE / "preprocessor.json").is_file():
            pytest.skip("no locally built preprocessor (Phase 2 p2_preproc_v1 or reference_baseline_v1)")
        pre_dir = tmp_path / "pre"
        pre_dir.mkdir()
        ref = ROOT / "artifacts/models/reference_baseline_v1"
        for name in ("preprocessor.json", "feature_config.json", "feature_schema.json"):
            (pre_dir / name).write_bytes((ref / name).read_bytes())
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 415)).astype(np.float32)
    y = (X[:, 0] > 0.5).astype(int)
    model = LogisticRegression(max_iter=200).fit(X, y)
    return write_bundle(tmp_path / "bundle", model, pre_dir, 0.3, {"algorithm": "logistic_regression"}), X


def test_bundle_roundtrip_bytes_and_probabilities(tiny_bundle):
    from src.phase2.serving import SepsisModel

    path, X = tiny_bundle
    model = SepsisModel.from_dir(path)
    clone = SepsisModel.from_bytes(SepsisModel.dir_to_bytes(path))
    p1, p2 = model.predict_proba(X), clone.predict_proba(X)
    assert p1.dtype == np.float32 and np.array_equal(p1, p2)
    assert model.threshold == 0.3 and model.decide(np.array([0.3, 0.29], np.float32)).tolist() == [1, 0]


def test_bundle_hash_ignores_mtime_and_location_but_tracks_content(tiny_bundle, tmp_path):
    import os
    import shutil
    import time

    from src.phase2.serving import SepsisModel

    path, _ = tiny_bundle
    sha, payload = SepsisModel.content_sha256(path), SepsisModel.dir_to_bytes(path)
    copy = tmp_path / "downloaded_again"
    shutil.copytree(path, copy)  # a second "download" of the same version
    later = time.time() + 3600
    for file in copy.iterdir():
        os.utime(file, (later, later))
    assert SepsisModel.content_sha256(copy) == sha
    assert SepsisModel.dir_to_bytes(copy) == payload  # deterministic broadcast bytes too

    threshold = copy / "threshold.json"
    threshold.write_text(threshold.read_text(encoding="utf-8").replace("0.3", "0.31"), encoding="utf-8")
    assert SepsisModel.content_sha256(copy) != sha
    (copy / "threshold.json").rename(copy / "threshold_renamed.json")
    assert SepsisModel.content_sha256(copy) != sha


def test_streaming_records_content_hash_not_zip_hash():
    source = (ROOT / "scripts/bigdata/run_streaming.py").read_text(encoding="utf-8")
    assert "model_sha256=SepsisModel.content_sha256(bundle_dir)" in source
    assert "hashlib.sha256(payload)" not in source


def test_bundle_rejects_wrong_width_and_wrong_order(tiny_bundle):
    from src.phase2.serving import ModelContractError, SepsisModel

    path, X = tiny_bundle
    model = SepsisModel.from_dir(path)
    with pytest.raises(ModelContractError):
        model.predict_proba(X[:, :400])
    with pytest.raises(ModelContractError):
        model.validate_contract(list(reversed(model.feature_names)))


@needs_reference
def test_phase1_booster_loads_through_generic_contract():
    from src.phase2.serving import SepsisModel

    model = SepsisModel.from_dir(ROOT / "artifacts/models/reference_baseline_v1")
    probabilities = model.predict_proba(np.zeros((3, 415), np.float32))
    assert probabilities.shape == (3,) and model.threshold == 0.45


# ------------------------------------------------------------------ selection policy
def _result(name, auprc, utility, latency=10.0):
    return {"algorithm": name, "run_id": name, "latency_ms_per_1k_rows": latency,
            "validation": {"AUPRC": auprc, "Utility": utility}}


def test_selection_ranks_by_auprc_and_enforces_eligibility():
    from src.phase2.registry import select

    winner, table = select([_result("a", 0.10, 0.30), _result("b", 0.12, -0.1), _result("c", 0.11, 0.2),
                            _result("d", 0.20, 0.4, latency=99999)])
    assert winner["algorithm"] == "c"  # b: negative utility, d: over latency budget
    assert [r["algorithm"] for r in table][:2] == ["d", "b"] and not table[0]["eligible"]


# ------------------------------------------------------------------ retraining gate evidence
def _gate_env(monkeypatch, tmp_path, labelled, ingested, minimum=200):
    from src.phase2 import retraining

    summary = tmp_path / "retraining_summary.json"
    monkeypatch.setattr(retraining, "SUMMARY", summary)
    monkeypatch.setattr(retraining.outcomes, "labelled_patients",
                        lambda: pd.DataFrame({"patient_id": [str(p) for p in labelled]}))
    monkeypatch.setattr(retraining.outcomes, "ingested_state", lambda: {str(p): "c" for p in ingested})
    monkeypatch.setattr(retraining, "load_phase2_config", lambda: {"retraining": {"min_new_patients": minimum}})
    return retraining, summary


def test_retraining_skip_is_recorded_and_history_kept(monkeypatch, tmp_path):
    retraining, summary = _gate_env(monkeypatch, tmp_path, labelled=range(250), ingested=range(250))
    summary.write_text(json.dumps({"cycles": [{"cycle_id": "cycle1", "status": "completed"}]}), encoding="utf-8")

    eligible, record = retraining.eligibility(trigger="airflow")
    assert not eligible and record["cycle_id"] == "cycle2" and record["new_labelled_patients"] == 0

    _gate_env(monkeypatch, tmp_path, labelled=range(290), ingested=range(250))
    eligible, record = retraining.eligibility(trigger="airflow")
    assert not eligible and record["new_labelled_patients"] == 40

    cycles = json.loads(summary.read_text(encoding="utf-8"))["cycles"]
    assert [c["cycle_id"] for c in cycles] == ["cycle1", "cycle2"]
    cycle2 = cycles[1]
    assert cycle2["status"] == "skipped" and cycle2["trigger"] == "airflow"
    assert [a["new_labelled_patients"] for a in cycle2["attempts"]] == [0, 40]  # first skip not overwritten


def test_retraining_gate_passes_without_writing(monkeypatch, tmp_path):
    retraining, summary = _gate_env(monkeypatch, tmp_path, labelled=range(500), ingested=range(250))
    eligible, record = retraining.eligibility()
    assert eligible and record["new_labelled_patients"] == 250 and record["cycle_id"] == "cycle1"
    assert not summary.exists()


def test_dag_gate_delegates_to_shared_eligibility():
    source = (ROOT / "dags/sepsis_phase2_retraining_dag.py").read_text(encoding="utf-8")
    assert "retraining.eligibility(" in source and "ingested_state(" not in source  # no duplicated gate


# ------------------------------------------------------------------ dashboard navigation
def test_realtime_and_model_pages_are_registered_in_navigation():
    source = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    for page in ("pages/1_predict.py", "pages/2_unit_watchlist.py", "pages/3_model_monitoring.py",
                 "pages/4_realtime_pipeline.py", "pages/5_model_management.py"):
        assert page in source
        assert (ROOT / "app" / page).is_file()


def test_realtime_page_has_no_hardcoded_threshold():
    source = (ROOT / "app/pages/4_realtime_pipeline.py").read_text(encoding="utf-8")
    assert "threshold = 0.45" not in source and "threshold_for(" in source


@needs_reference
def test_threshold_for_falls_back_to_reference(monkeypatch):
    from src.phase2 import model_catalog

    monkeypatch.setattr(model_catalog, "deployed", lambda: None)
    value, source = model_catalog.threshold_for("anything")
    assert value == json.loads((ROOT / "artifacts/models/reference_baseline_v1/threshold.json").read_text())["threshold"]
    assert "reference" in source
