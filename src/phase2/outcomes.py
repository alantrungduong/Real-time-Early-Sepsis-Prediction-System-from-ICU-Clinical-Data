"""Delayed-label ledger: the only door through which labels enter a retraining snapshot.

Outcomes are published on ``icu.outcomes`` (or written to an inbox directory)
by the replay producer only after a patient's simulated ICU episode has ended
plus ``label_delay_hours``. The vitals stream never carries labels.

Gate (every rule is enforced here, not assumed from the producer):

* the patient must belong to a ``replay_w*`` cohort — outcomes for hold-out,
  calibration, promotion or train patients are rejected;
* ``episode_complete`` must be true and the release time must be at or after
  discharge + delay;
* labels must cover ``n_hours`` distinct, increasing ICU hours, values in {0, 1};
* the first message per ``outcome_id`` wins; repeats are counted as duplicates.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.phase2 import splits
from src.phase2.config import OUTCOME_DIR, STATE_DIR, read_json, write_json

LEDGER = OUTCOME_DIR / "ledger.parquet"
INBOX = OUTCOME_DIR / "inbox"
INGESTED = STATE_DIR / "ingested_patients.json"


def validate(message: dict[str, Any], cohort_of: dict[str, str]) -> list[str]:
    errors = []
    pid = str(message.get("patient_id", ""))
    cohort = cohort_of.get(pid)
    if cohort is None or not cohort.startswith("replay_"):
        errors.append(f"patient {pid} is not in a replay cohort ({cohort})")
    if not message.get("episode_complete"):
        errors.append("episode not complete")
    try:
        discharge = pd.Timestamp(message["sim_discharge_time"])
        release = pd.Timestamp(message["sim_release_time"])
        if release < discharge + pd.Timedelta(hours=int(message.get("label_delay_hours", 0))):
            errors.append("released before discharge + delay")
    except Exception:  # noqa: BLE001
        errors.append("missing/invalid simulated release time")
    labels = message.get("labels") or []
    hours = [int(h) for h, _ in labels]
    if len(labels) != int(message.get("n_hours", -1)):
        errors.append("label count != n_hours")
    if hours != sorted(set(hours)):
        errors.append("ICU hours not unique/increasing")
    if any(v not in (0, 1) for _, v in labels):
        errors.append("label outside {0,1}")
    return errors


def _read_ledger() -> pd.DataFrame:
    if LEDGER.is_file():
        return pd.read_parquet(LEDGER)
    return pd.DataFrame(columns=["outcome_id", "patient_id", "n_hours", "ever_septic", "labels_json",
                                 "sim_release_time", "received_at", "channel"])


def ingest(messages: Iterable[dict[str, Any]], channel: str) -> dict[str, Any]:
    split_frame, _ = splits.load_phase2_split()
    cohort_of = dict(zip(split_frame["patient_id"].astype(str), split_frame["p2_cohort"]))
    ledger = _read_ledger()
    known = set(ledger["outcome_id"])
    accepted, rejected, duplicates = [], [], 0
    now = datetime.now(timezone.utc).isoformat()
    for message in messages:
        oid = str(message.get("outcome_id"))
        if oid in known:
            duplicates += 1
            continue
        errors = validate(message, cohort_of)
        if errors:
            rejected.append({"outcome_id": oid, "errors": errors})
            continue
        known.add(oid)
        accepted.append({"outcome_id": oid, "patient_id": str(message["patient_id"]),
                         "n_hours": int(message["n_hours"]), "ever_septic": int(message["ever_septic"]),
                         "labels_json": json.dumps(message["labels"]),
                         "sim_release_time": message["sim_release_time"], "received_at": now, "channel": channel})
    if accepted:
        ledger = pd.concat([ledger, pd.DataFrame(accepted)], ignore_index=True)
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(LEDGER, index=False)
    return {"accepted": len(accepted), "rejected": len(rejected), "duplicates": duplicates,
            "rejections": rejected[:20], "ledger_patients": int(ledger["patient_id"].nunique())}


def ingest_inbox(inbox: Path = INBOX) -> dict[str, Any]:
    messages = []
    for path in sorted(inbox.glob("*.jsonl")) if inbox.is_dir() else []:
        messages += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ingest(messages, "files")


def ingest_kafka(bootstrap: str, topic: str = "icu.outcomes", idle_seconds: float = 10.0) -> dict[str, Any]:
    """Drain the outcomes topic with a committed consumer group (re-runs read only new messages)."""
    from confluent_kafka import Consumer

    consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": "sepsis-outcomes-ledger",
                         "auto.offset.reset": "earliest", "enable.auto.commit": False})
    consumer.subscribe([topic])
    messages, idle = [], 0.0
    while idle < idle_seconds:
        record = consumer.poll(1.0)
        if record is None:
            idle += 1.0
            continue
        if record.error():
            continue
        idle = 0.0
        messages.append(json.loads(record.value().decode("utf-8")))
    result = ingest(messages, "kafka")  # ledger written before offsets are committed
    if messages:
        consumer.commit(asynchronous=False)
    consumer.close()
    result["messages_read"] = len(messages)
    return result


def labelled_patients() -> pd.DataFrame:
    return _read_ledger()


def ingested_state() -> dict[str, str]:
    """patient_id -> snapshot that first used its labels."""
    return read_json(INGESTED, {}) or {}


def mark_ingested(patient_ids: list[str], snapshot_id: str) -> None:
    state = ingested_state()
    for pid in patient_ids:
        state.setdefault(pid, snapshot_id)
    write_json(INGESTED, state)
