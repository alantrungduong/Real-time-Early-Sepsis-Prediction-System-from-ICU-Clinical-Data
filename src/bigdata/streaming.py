"""Real-time scoring of ICU patient-hour events with Spark Structured Streaming.

Kafka (``icu.vitals``, keyed by patient) -> parse -> per-patient state -> score
-> Silver accepted events + Gold scores + alerts (Kafka ``sepsis.alerts``).

Design decisions, each forced by the data rather than chosen for convenience:

* **ICULOS is a logical ICU-hour sequence, not a wall-clock event time.** It is
  therefore never used as a watermark. Ordering and de-duplication are done in
  per-patient state on ``(patient_id, ICULOS)``.
* **Features are recomputed over the patient's full history** on every update,
  through ``patient_features.patient_feature_matrix``. That function is
  bit-identical to the batch builder, and the batch builder is bit-identical to
  the Spark port, so a streamed score equals the batch score for the same hour
  by construction - and the tests check it anyway. Expanding features (running
  mean/min/max since admission) make a bounded-window incremental scheme
  inexact, which is why the history is kept.
* **Duplicates** (same patient, same ICULOS) are dropped; the first delivery wins.
* **Late events** (an ICULOS below one already scored) are inserted and scored.
  Their features only use hours <= their own, so their score is correct; scores
  already emitted for later hours are *not* retracted, and the row is flagged
  ``late=1`` so the gap is visible.
* **Alerts fire on transition**: the first hour a patient's risk crosses the
  frozen threshold, and again only after it has dropped back below.
* Patients idle for ``timeout`` are evicted from state (discharge) - in
  continuous mode only. A processing-time timeout makes Spark schedule a
  no-data batch on every trigger (wall-clock timeouts can expire at any time),
  so an ``availableNow`` drain would never terminate; drains run without it.

The core is the pure function :func:`process_patient_events`, which is what the
Spark state function calls and what the unit tests exercise directly.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.bigdata.schema import PATIENT_KEY, TIME_KEY, clinical_columns, label_column

#: Columns carried by every event and kept in the per-patient history.
HISTORY_COLUMNS = [*clinical_columns(), label_column()]


def event_schema():
    """Schema of one ``icu.vitals`` JSON event."""
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

    fields = [StructField(PATIENT_KEY, StringType(), False)]
    fields += [StructField(column, DoubleType(), True) for column in clinical_columns()]
    fields += [
        StructField(label_column(), IntegerType(), True),
        StructField("event_id", StringType(), True),
        StructField("produced_at", StringType(), True),
        # Phase 2 replay: SIMULATED clinical time (no real calendar exists in the corpus).
        StructField("sim_event_time", StringType(), True),
    ]
    return StructType(fields)


OUTPUT_COLUMNS = (
    [PATIENT_KEY, TIME_KEY]
    + [c for c in clinical_columns() if c != TIME_KEY]
    + [label_column(), "risk_score", "prediction", "alert", "late", "n_history",
       "ingest_ts_ms", "scored_at_ms", "model_version"]
)


def output_schema() -> str:
    clinical = ", ".join(f"{c} double" for c in clinical_columns() if c != TIME_KEY)
    return (
        f"{PATIENT_KEY} string, {TIME_KEY} int, {clinical}, {label_column()} int, "
        "risk_score float, prediction int, alert int, late int, n_history int, "
        "ingest_ts_ms long, scored_at_ms long, model_version string"
    )


STATE_SCHEMA = (
    "history binary, n_rows int, scored_max double, alert_active boolean, "
    "n_events long, n_duplicates long, n_late long"
)


@dataclass
class PatientState:
    """Everything kept for one patient between micro-batches."""

    history: np.ndarray = field(default_factory=lambda: np.empty((0, len(HISTORY_COLUMNS))))
    scored_max: float = -np.inf
    alert_active: bool = False
    n_events: int = 0
    n_duplicates: int = 0
    n_late: int = 0

    def to_row(self) -> tuple:
        return (
            self.history.astype(np.float64).tobytes(),
            int(self.history.shape[0]),
            float(self.scored_max),
            bool(self.alert_active),
            int(self.n_events),
            int(self.n_duplicates),
            int(self.n_late),
        )

    @classmethod
    def from_row(cls, row: tuple) -> "PatientState":
        history, n_rows, scored_max, alert_active, n_events, n_duplicates, n_late = row
        matrix = np.frombuffer(bytes(history), dtype=np.float64).reshape(int(n_rows), len(HISTORY_COLUMNS))
        return cls(matrix.copy(), float(scored_max), bool(alert_active), int(n_events), int(n_duplicates), int(n_late))


class Scorer:
    """Frozen model + preprocessor, scoring one patient's history at a time.

    ``kind="xgboost_booster"``: Phase 1 path (raw booster JSON bytes).
    ``kind="bundle"``: Phase 2 path — ``model_bytes`` is a zipped serving bundle
    (any of the six algorithms) read through :class:`src.phase2.serving.SepsisModel`;
    its own preprocessor and threshold are used, the arguments are ignored.
    """

    def __init__(self, model_bytes: bytes, fitted_dict: dict, config: dict, threshold: float, version: str,
                 kind: str = "xgboost_booster"):
        from src.bigdata.features import lookback_feature_names
        from src.pipelines.processing.preprocessor import FittedPreprocessor

        self.kind = kind
        self.version = version
        if kind == "bundle":
            from src.phase2.serving import SepsisModel

            self.model = SepsisModel.from_bytes(model_bytes, version)
            self.fitted = self.model.fitted
            self.config = self.model.feature_config
            self.threshold = float(self.model.threshold)
            self.feature_names = list(self.model.feature_names)
            return
        import xgboost as xgb

        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(model_bytes))
        self.booster.set_param({"nthread": 1})
        self.fitted = FittedPreprocessor.from_dict(fitted_dict)
        self.config = config
        self.threshold = float(threshold)
        self.feature_names = lookback_feature_names(
            self.fitted.feature_columns, int(config["features"]["lookback_hours"])
        )

    def probabilities(self, history: pd.DataFrame) -> np.ndarray:
        from src.bigdata.patient_features import patient_feature_matrix

        matrix = patient_feature_matrix(history, self.fitted, self.config)
        if self.kind == "bundle":
            return self.model.predict_proba(matrix)
        import xgboost as xgb

        from src.shared.math import sigmoid

        margins = self.booster.predict(xgb.DMatrix(matrix, feature_names=self.feature_names), output_margin=True)
        return sigmoid(margins)


def process_patient_events(
    patient_id: str,
    state: PatientState,
    events: pd.DataFrame,
    scorer: Scorer,
    now_ms: int | None = None,
) -> tuple[PatientState, pd.DataFrame]:
    """Apply one micro-batch of events for one patient; return new state and output rows.

    ``events`` must carry the clinical columns, the label and optionally
    ``ingest_ts_ms``; their row order is the delivery order (first wins).
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    state.n_events += len(events)
    incoming = events.copy()
    incoming[TIME_KEY] = pd.to_numeric(incoming[TIME_KEY], errors="coerce")
    incoming = incoming[incoming[TIME_KEY].notna()]

    seen = set(state.history[:, HISTORY_COLUMNS.index(TIME_KEY)].tolist())
    accepted_rows, accepted_ingest = [], {}
    for _, row in incoming.iterrows():
        hour = float(row[TIME_KEY])
        if hour in seen:
            state.n_duplicates += 1
            continue
        seen.add(hour)
        accepted_rows.append([float(row[c]) if pd.notna(row[c]) else np.nan for c in HISTORY_COLUMNS])
        accepted_ingest[hour] = int(row["ingest_ts_ms"]) if "ingest_ts_ms" in row and pd.notna(row["ingest_ts_ms"]) else now_ms

    if not accepted_rows:
        return state, pd.DataFrame(columns=OUTPUT_COLUMNS)

    combined = np.vstack([state.history, np.asarray(accepted_rows, dtype=np.float64)])
    order = np.argsort(combined[:, HISTORY_COLUMNS.index(TIME_KEY)], kind="stable")
    state.history = combined[order]
    history = pd.DataFrame(state.history, columns=HISTORY_COLUMNS)
    history.insert(0, PATIENT_KEY, patient_id)
    probabilities = scorer.probabilities(history)

    output = []
    times = state.history[:, HISTORY_COLUMNS.index(TIME_KEY)]
    for hour in sorted(accepted_ingest):  # emit new hours in ICU order
        position = int(np.searchsorted(times, hour))
        probability = np.float32(probabilities[position])
        prediction = int(probabilities[position] >= scorer.threshold)
        late = int(hour < state.scored_max)
        if late:
            state.n_late += 1
        alert = 0
        if not late:
            if prediction and not state.alert_active:
                alert, state.alert_active = 1, True
            elif not prediction:
                state.alert_active = False
        values = history.iloc[position]
        record: dict[str, Any] = {PATIENT_KEY: patient_id, TIME_KEY: int(hour)}
        for column in clinical_columns():
            if column != TIME_KEY:
                record[column] = values[column]
        label = values[label_column()]
        record.update(
            {
                label_column(): int(label) if pd.notna(label) else None,
                "risk_score": probability,
                "prediction": prediction,
                "alert": alert,
                "late": late,
                "n_history": position + 1,
                "ingest_ts_ms": accepted_ingest[hour],
                "scored_at_ms": now_ms,
                "model_version": scorer.version,
            }
        )
        output.append(record)
        if not late:
            state.scored_max = max(state.scored_max, hour)
    frame = pd.DataFrame(output, columns=OUTPUT_COLUMNS)
    frame["risk_score"] = frame["risk_score"].astype(np.float32)
    return state, frame


# ---------------------------------------------------------------- Spark wiring

_SCORER_CACHE: dict[str, Scorer] = {}


def make_state_function(model_bytes_broadcast, fitted_dict: dict, config: dict, threshold: float,
                        version: str, timeout_ms: int | None, kind: str = "xgboost_booster"):
    """Build the ``applyInPandasWithState`` function (runs on the executors).

    The model is pinned when the query starts: one concrete version is
    broadcast, cached per Python worker by its version label, and never
    re-resolved during a micro-batch.
    """

    def update(key, frames, group_state):
        if group_state.hasTimedOut:
            group_state.remove()
            return
        scorer = _SCORER_CACHE.get(version)
        if scorer is None:
            scorer = _SCORER_CACHE[version] = Scorer(
                model_bytes_broadcast.value, fitted_dict, config, threshold, version, kind
            )
        state = PatientState.from_row(group_state.get) if group_state.exists else PatientState()
        events = pd.concat(list(frames), ignore_index=True)
        if "kafka_offset" in events:
            events = events.sort_values(["kafka_partition", "kafka_offset"], kind="stable")
        state, output = process_patient_events(str(key[0]), state, events, scorer)
        group_state.update(state.to_row())
        if timeout_ms:
            group_state.setTimeoutDuration(timeout_ms)
        if not output.empty:
            yield output

    return update


def parse_events(raw):
    """Kafka records (or JSON text lines) -> typed event columns + ingest metadata."""
    from pyspark.sql import functions as F

    value = F.col("value").cast("string")
    parsed = raw.select(
        F.from_json(value, event_schema()).alias("event"),
        *[F.col(c) for c in ("partition", "offset", "timestamp") if c in raw.columns],
    )
    columns = [F.col(f"event.{c}").alias(c)
               for c in [PATIENT_KEY, *clinical_columns(), label_column(), "event_id", "sim_event_time"]]
    if "timestamp" in raw.columns:
        columns += [
            F.col("partition").alias("kafka_partition"),
            F.col("offset").alias("kafka_offset"),
            (F.unix_millis(F.col("timestamp"))).alias("ingest_ts_ms"),
        ]
    else:
        columns += [F.lit(0).alias("kafka_partition"), F.lit(None).cast("long").alias("kafka_offset"),
                    F.unix_millis(F.current_timestamp()).alias("ingest_ts_ms")]
    return parsed.select(*columns).where(F.col(PATIENT_KEY).isNotNull() & F.col(TIME_KEY).isNotNull())


def build_scoring_stream(events, model, model_bytes_broadcast, timeout_minutes: float | None = 30.0,
                         kind: str = "xgboost_booster"):
    """Typed events -> scored rows, via per-patient state.

    ``timeout_minutes=None`` disables idle-patient eviction (required for
    ``availableNow`` drains; see the module docstring).
    """
    from pyspark.sql.streaming.state import GroupStateTimeout

    timeout_ms = int(timeout_minutes * 60_000) if timeout_minutes else None
    function = make_state_function(
        model_bytes_broadcast,
        model.fitted.to_dict(),
        model.config,
        model.threshold,
        model.name,
        timeout_ms,
        kind,
    )
    return events.groupBy(PATIENT_KEY).applyInPandasWithState(
        function,
        outputStructType=output_schema(),
        stateStructType=STATE_SCHEMA,
        outputMode="append",
        timeoutConf=GroupStateTimeout.ProcessingTimeTimeout if timeout_ms else GroupStateTimeout.NoTimeout,
    )


def alert_payload_columns():
    """Kafka key/value for the ``sepsis.alerts`` topic (alert_id is idempotent)."""
    from pyspark.sql import functions as F

    payload = F.to_json(
        F.struct(
            F.concat_ws(":", F.col(PATIENT_KEY), F.col(TIME_KEY).cast("string")).alias("alert_id"),
            F.col(PATIENT_KEY), F.col(TIME_KEY), F.col("risk_score"), F.col("model_version"),
            F.col("scored_at_ms"),
        )
    )
    return [F.col(PATIENT_KEY).alias("key"), payload.alias("value")]


def to_json_event(row: dict[str, Any], sequence: int) -> str:
    """Producer-side serialization; NaN becomes null."""
    clean = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
    clean["event_id"] = f"{row[PATIENT_KEY]}:{int(row[TIME_KEY])}:{sequence}"
    clean["produced_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return json.dumps(clean, separators=(",", ":"))
