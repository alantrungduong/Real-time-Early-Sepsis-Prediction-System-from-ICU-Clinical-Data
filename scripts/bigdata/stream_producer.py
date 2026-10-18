"""Replay ICU patient-hours as a live event stream (simulated bedside feed).

    # into Kafka (inside the Docker network), one simulated ICU hour per second:
    python scripts/bigdata/stream_producer.py --patients 200 --hour-interval 1
    # into a directory of JSON-lines files (no Kafka needed):
    python scripts/bigdata/stream_producer.py --sink files --out-dir data/stream_input --patients 20

Patients are taken from the frozen hold-out split, so no event the model was
trained on is replayed. Their hours are interleaved the way a monitored unit
produces them: every patient's hour 0, then every patient's hour 1, and so on.

Fault injection, to exercise the streaming job's guarantees:
  --duplicate-every K   resend every K-th event (at-least-once delivery)
  --late-every K        swap every K-th pair of consecutive hours of a patient
                        (out-of-order arrival)

``SepsisLabel`` travels with each event as ground truth for evaluation only;
the streaming scorer never reads it as a feature.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402

from src.bigdata.schema import PATIENT_KEY, TIME_KEY, data_schema  # noqa: E402
from src.bigdata.streaming import HISTORY_COLUMNS, to_json_event  # noqa: E402


def holdout_patients(n: int) -> list[str]:
    from src.pipelines.config import load_config, resolve_project_path
    from src.pipelines.splits.holdout import HOLDOUT, load_split, split_patient_ids

    config = load_config()
    table, _ = load_split(resolve_project_path(config["holdout"]["manifest_dir"]),
                          config["holdout"]["split_version"])
    return sorted(split_patient_ids(table, HOLDOUT))[:n]


def load_events(patient_ids: list[str], raw_dir: Path, max_hours: int | None) -> dict[str, list[dict]]:
    from src.pipelines.processing.silver_pipeline import _read_patient

    files = {path.stem: path for path in raw_dir.rglob("*.psv")}
    timelines: dict[str, list[dict]] = {}
    for pid in patient_ids:
        frame = _read_patient(files[pid], data_schema()).sort_values(TIME_KEY)
        if max_hours:
            frame = frame.head(max_hours)
        rows = frame[[PATIENT_KEY, *HISTORY_COLUMNS]].to_dict("records")
        for row in rows:
            row[TIME_KEY] = float(row[TIME_KEY])
            label = row.get("SepsisLabel")
            row["SepsisLabel"] = None if pd.isna(label) else int(label)
        timelines[pid] = rows
    return timelines


def interleave(timelines: dict[str, list[dict]], late_every: int, duplicate_every: int):
    """Yield (hour_index, event) in bedside order, with optional faults injected."""
    if late_every:
        for rows in timelines.values():
            for index in range(late_every - 1, len(rows) - 1, late_every):
                rows[index], rows[index + 1] = rows[index + 1], rows[index]
    longest = max((len(rows) for rows in timelines.values()), default=0)
    sequence = 0
    for hour in range(longest):
        for pid in sorted(timelines):
            rows = timelines[pid]
            if hour < len(rows):
                sequence += 1
                yield hour, rows[hour], sequence
                if duplicate_every and sequence % duplicate_every == 0:
                    yield hour, rows[hour], sequence  # same payload, delivered twice


def ensure_topics(bootstrap: str, topics: dict[str, int]) -> None:
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=20).topics)
    missing = [NewTopic(name, num_partitions=parts, replication_factor=1)
               for name, parts in topics.items() if name not in existing]
    if missing:
        for name, future in admin.create_topics(missing).items():
            future.result()
            print(f"  created topic {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sink", choices=["kafka", "files"], default="kafka")
    parser.add_argument("--bootstrap", default="kafka:9092")
    parser.add_argument("--topic", default="icu.vitals")
    parser.add_argument("--alerts-topic", default="sepsis.alerts")
    parser.add_argument("--out-dir", default=str(_ROOT / "data" / "stream_input"))
    parser.add_argument("--raw-dir", default=str(_ROOT / "data" / "raw"))
    parser.add_argument("--patients", type=int, default=50)
    parser.add_argument("--patient-ids", default=None, help="Comma list; overrides --patients")
    parser.add_argument("--max-hours", type=int, default=None)
    parser.add_argument("--hour-interval", type=float, default=1.0, help="Seconds between simulated hours")
    parser.add_argument("--duplicate-every", type=int, default=0)
    parser.add_argument("--late-every", type=int, default=0)
    parser.add_argument("--hours-per-file", type=int, default=6, help="files sink: hours per file")
    args = parser.parse_args(argv)

    ids = args.patient_ids.split(",") if args.patient_ids else holdout_patients(args.patients)
    timelines = load_events(ids, Path(args.raw_dir), args.max_hours)
    total = sum(len(rows) for rows in timelines.values())
    print(f"Replaying {len(ids)} hold-out patients, {total} patient-hours -> {args.sink}")

    sent = 0
    started = time.time()
    if args.sink == "files":
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        buckets: dict[int, list[str]] = {}
        for hour, event, sequence in interleave(timelines, args.late_every, args.duplicate_every):
            buckets.setdefault(hour // args.hours_per_file, []).append(to_json_event(event, sequence))
        for index, lines in sorted(buckets.items()):
            path = out / f"events_{index:05d}.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            sent += len(lines)
        print(f"  wrote {sent} events in {len(buckets)} files to {out}")
        return 0

    from confluent_kafka import Producer

    ensure_topics(args.bootstrap, {args.topic: 4, args.alerts_topic: 1})
    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 20, "acks": "all"})
    current_hour = 0
    for hour, event, sequence in interleave(timelines, args.late_every, args.duplicate_every):
        if hour != current_hour:
            producer.flush()
            print(f"  hour {current_hour}: {sent} events sent", flush=True)
            current_hour = hour
            time.sleep(args.hour_interval)
        producer.produce(args.topic, key=event[PATIENT_KEY], value=to_json_event(event, sequence))
        producer.poll(0)
        sent += 1
    producer.flush()
    elapsed = time.time() - started
    print(f"  done: {sent} events in {elapsed:.1f}s ({sent / max(elapsed, 1e-9):.1f} events/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
