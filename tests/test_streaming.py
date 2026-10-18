"""Streaming must score each ICU hour exactly as the batch pipeline does.

Three layers are tested:

1. ``patient_feature_matrix`` (the single-patient builder streaming uses) is
   bit-identical to the batch ``build_model_matrix``.
2. ``process_patient_events`` (the per-patient state transition) reproduces
   batch probabilities under arbitrary micro-batching, drops duplicates, flags
   late events, and fires alerts on transitions only.
3. A real Spark Structured Streaming run over a file source, stopped and
   restarted from its checkpoint, scores every patient-hour exactly once with
   the batch probability.
"""

from __future__ import annotations

import json
import random
import shutil
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.bigdata.schema import PATIENT_KEY, TIME_KEY, data_schema
from src.shared.paths import PROJECT_ROOT

pytest.importorskip("pyspark", reason="PySpark is not installed")

from src.bigdata import streaming  # noqa: E402
from src.bigdata.patient_features import patient_feature_matrix  # noqa: E402
from bigdata_helpers import model_for_tests  # noqa: E402  (pytest puts tests/ on sys.path; a site-packages "tests" shadows the dotted name)

RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _patients(n: int) -> list[Path]:
    files = sorted(RAW_DIR.rglob("*.psv"), key=lambda p: p.stem)
    if not files:
        pytest.skip("No raw patient files available")
    step = max(1, len(files) // n)
    return files[::step][:n]


def _frame(path: Path) -> pd.DataFrame:
    from src.pipelines.processing.silver_pipeline import _read_patient

    return _read_patient(path, data_schema()).sort_values(TIME_KEY).reset_index(drop=True)


@pytest.fixture(scope="module")
def paths() -> list[Path]:
    return _patients(40)


@pytest.fixture(scope="module")
def model(paths, tmp_path_factory):
    return model_for_tests(paths, tmp_path_factory.mktemp("model"))


@pytest.fixture(scope="module")
def scorer(model):
    return streaming.Scorer(model.model_bytes, model.fitted.to_dict(), model.config, model.threshold, model.name)


@pytest.fixture(scope="module")
def batch_probabilities(paths, model) -> dict[str, np.ndarray]:
    """Reference: the frozen batch builder over all patients at once."""
    import xgboost as xgb

    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.shared.math import sigmoid

    built = build_model_matrix(pd.concat([_frame(p) for p in paths], ignore_index=True), model.fitted, model.config)
    booster = xgb.Booster()
    booster.load_model(bytearray(model.model_bytes))
    probabilities = sigmoid(booster.predict(xgb.DMatrix(built.matrix, feature_names=built.feature_names),
                                            output_margin=True))
    groups = built.groups()
    return {pid: probabilities[groups == pid] for pid in dict.fromkeys(groups.tolist())}


def test_single_patient_builder_is_bit_identical_to_batch(paths, model) -> None:
    from src.pipelines.processing.model_matrix import build_model_matrix

    frames = [_frame(p) for p in paths]
    batch = build_model_matrix(pd.concat(frames, ignore_index=True), model.fitted, model.config).matrix
    single = np.vstack([patient_feature_matrix(f, model.fitted, model.config) for f in frames])
    assert batch.shape == single.shape
    assert int((batch != single).sum()) == 0


def _stream(scorer, frame: pd.DataFrame, batches: list[pd.DataFrame]):
    state = streaming.PatientState()
    outputs = []
    for events in batches:
        state, out = streaming.process_patient_events(frame[PATIENT_KEY].iloc[0], state, events, scorer, now_ms=0)
        state = streaming.PatientState.from_row(state.to_row())  # round-trip like the state store
        outputs.append(out)
    return state, pd.concat(outputs, ignore_index=True)


def test_any_micro_batching_reproduces_batch_scores(paths, scorer, batch_probabilities) -> None:
    rng = random.Random(7)
    for path in paths[:15]:
        frame = _frame(path)
        cuts = sorted(rng.sample(range(1, len(frame)), min(4, len(frame) - 1))) if len(frame) > 1 else []
        pieces = np.split(frame, cuts)
        _, out = _stream(scorer, frame, [piece for piece in pieces if len(piece)])
        out = out.sort_values(TIME_KEY)
        expected = batch_probabilities[frame[PATIENT_KEY].iloc[0]].astype(np.float32)
        assert out[TIME_KEY].tolist() == frame[TIME_KEY].astype(int).tolist()
        assert np.array_equal(out["risk_score"].to_numpy(np.float32), expected)
        assert out["late"].sum() == 0


def test_duplicates_are_dropped(paths, scorer) -> None:
    frame = _frame(paths[1])
    doubled = pd.concat([frame.iloc[:5], frame.iloc[2:7], frame.iloc[4:5]], ignore_index=True)
    state, out = _stream(scorer, frame, [doubled, frame.iloc[3:9]])
    assert out[TIME_KEY].tolist() == frame[TIME_KEY].iloc[:9].astype(int).tolist()
    assert state.n_duplicates == (len(doubled) + 6) - 9


def test_late_event_is_scored_correctly_and_flagged(paths, scorer, batch_probabilities) -> None:
    frame = _frame(paths[2])
    assert len(frame) >= 6
    held_back = frame.iloc[[3]]
    _, out = _stream(scorer, frame, [frame.drop(index=3).iloc[:5], held_back])
    late = out[out["late"] == 1]
    assert late[TIME_KEY].tolist() == [int(frame[TIME_KEY].iloc[3])]
    expected = batch_probabilities[frame[PATIENT_KEY].iloc[0]][3]
    assert late["risk_score"].iloc[0] == np.float32(expected)


def test_alerts_fire_on_transitions_only(scorer) -> None:
    class Fixed:
        threshold = 0.5
        version = "fixed"

        def __init__(self, sequence):
            self.sequence = sequence

        def probabilities(self, history):
            return np.asarray(self.sequence[: len(history)], dtype=np.float32)

    risks = [0.1, 0.7, 0.8, 0.2, 0.9, 0.95]
    frame = pd.DataFrame({c: np.nan for c in streaming.HISTORY_COLUMNS}, index=range(len(risks)))
    frame[TIME_KEY] = np.arange(1, len(risks) + 1, dtype=float)
    frame[PATIENT_KEY] = "p000000"
    state, out = _stream(Fixed(risks), frame, [frame.iloc[[i]] for i in range(len(risks))])
    assert out["alert"].tolist() == [0, 1, 0, 0, 1, 0]


def test_state_round_trips_through_bytes(paths) -> None:
    frame = _frame(paths[0])
    state = streaming.PatientState(history=frame[streaming.HISTORY_COLUMNS].to_numpy(float), scored_max=7.0,
                                   alert_active=True, n_events=11, n_duplicates=2, n_late=1)
    restored = streaming.PatientState.from_row(state.to_row())
    assert np.array_equal(restored.history, state.history, equal_nan=True)
    assert (restored.scored_max, restored.alert_active, restored.n_events) == (7.0, True, 11)


@pytest.mark.skipif(shutil.which("java") is None and not __import__("os").environ.get("JAVA_HOME"),
                    reason="Java is required for Spark")
def test_structured_streaming_end_to_end_with_restart(tmp_path, paths, model, batch_probabilities) -> None:
    """File source -> state -> sinks; stop, add data, restart from the checkpoint."""
    from scripts.bigdata import run_streaming

    chosen = paths[:6]
    frames = {p.stem: _frame(p) for p in chosen}
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    def write_chunk(name: str, rows: list[dict]) -> None:
        lines = [streaming.to_json_event(row, i) for i, row in enumerate(rows)]
        (input_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def rows_for(hour_slice: slice, duplicate: bool) -> list[dict]:
        out = []
        for frame in frames.values():
            part = frame.iloc[hour_slice][[PATIENT_KEY, *streaming.HISTORY_COLUMNS]].to_dict("records")
            for row in part:
                row["SepsisLabel"] = int(row["SepsisLabel"])
            out += part + (part[:2] if duplicate else [])
        return out

    args = Namespace(
        label="pytest_stream", source="files", bootstrap="", topic="", alerts_topic="",
        input_dir=str(input_dir), lake_root=(tmp_path / "lake").as_posix(), serving_dir=None,
        checkpoint_dir=(tmp_path / "ckpt").as_posix(), model_dir=str(model.model_dir), master="local[2]",
        partitions=2, trigger_seconds=1, available_now=True, run_seconds=0, max_offsets=1000,
        max_files=1, timeout_minutes=30.0, report_dir=str(tmp_path / "reports"),
    )
    if model.name == "test-only":
        pytest.skip("End-to-end run needs the frozen model directory on disk")

    write_chunk("events_00000.jsonl", rows_for(slice(0, 4), duplicate=True))
    first = run_streaming.run(args)
    write_chunk("events_00001.jsonl", rows_for(slice(4, None), duplicate=True))
    second = run_streaming.run(args)  # same checkpoint: must resume, not reprocess

    assert not first["errors"] and not second["errors"]
    scores = pd.read_parquet(Path(args.lake_root) / "gold" / "stream_scores")
    assert not scores.duplicated([PATIENT_KEY, TIME_KEY]).any(), "a patient-hour was scored twice"
    expected_rows = sum(len(f) for f in frames.values())
    assert len(scores) == expected_rows
    for pid, frame in frames.items():
        got = scores[scores[PATIENT_KEY] == pid].sort_values(TIME_KEY)["risk_score"].to_numpy(np.float32)
        assert np.array_equal(got, batch_probabilities[pid].astype(np.float32)), pid
    bronze = pd.read_parquet(Path(args.lake_root) / "bronze" / "stream_events")
    assert len(bronze) == expected_rows + 2 * len(frames) * 2  # duplicates are kept in Bronze
    json.dumps(second)  # report is serializable
