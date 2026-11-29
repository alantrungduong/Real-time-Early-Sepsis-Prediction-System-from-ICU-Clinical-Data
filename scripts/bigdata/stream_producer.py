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


# ----------------------------------------------------------------- Phase 2 replay

#: Simulated calendar origin. The PhysioNet corpus has no wall-clock timeline;
#: every admission/event time derived from it is SIMULATED and labelled as such.
SIM_EPOCH = pd.Timestamp("2026-01-01T00:00:00Z")


def phase2_patients(cohort: str, n: int, seed: int) -> list[str]:
    """Deterministic, seeded draw of ``n`` patients from a Phase 2 replay cohort."""
    from src.phase2 import splits

    if not cohort.startswith("replay_"):
        raise SystemExit("Phase 2 replay only streams replay_w* cohorts (never holdout/train/validation)")
    frame, _ = splits.load_phase2_split()
    return splits.deterministic_subsample(splits.cohort_ids(frame, cohort), n, seed, f"replay|{cohort}")


def replay_schedule(timelines: dict[str, list[dict]], admissions_per_hour: int, label_delay_hours: int,
                    duplicate_every: int = 0, seed: int = 0):
    """Yield ``(sim_hour, kind, payload)`` in simulated-time order.

    * Admissions are staggered: ``admissions_per_hour`` new patients per
      simulated hour (0 = all admitted at hour 0), in a seeded order.
    * ``kind == "vitals"``: one patient-hour WITHOUT its label.
    * ``kind == "outcome"``: the patient's per-hour labels, released
      ``label_delay_hours`` simulated hours after the last ICU hour (episode
      complete). Original PhysioNet label semantics are preserved verbatim.
    """
    import numpy as np

    order = sorted(timelines)
    np.random.default_rng(seed).shuffle(order)
    admit = {pid: (i // admissions_per_hour if admissions_per_hour else 0) for i, pid in enumerate(order)}
    events = []
    for pid in order:
        rows = timelines[pid]
        for offset, row in enumerate(rows):
            vitals = {k: v for k, v in row.items() if k != "SepsisLabel"}
            events.append((admit[pid] + offset, 0, pid, offset, "vitals", vitals))
        release = admit[pid] + len(rows) - 1 + label_delay_hours
        outcome = {
            "patient_id": pid, "outcome_id": f"{pid}:final", "episode_complete": True,
            "n_hours": len(rows), "labels": [[int(r[TIME_KEY]), r["SepsisLabel"]] for r in rows],
            "ever_septic": int(any((r["SepsisLabel"] or 0) == 1 for r in rows)),
            "sim_discharge_time": (SIM_EPOCH + pd.Timedelta(hours=admit[pid] + len(rows) - 1)).isoformat(),
            "sim_release_time": (SIM_EPOCH + pd.Timedelta(hours=release)).isoformat(),
            "label_delay_hours": label_delay_hours,
        }
        events.append((release, 1, pid, len(rows), "outcome", outcome))
    events.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
    sequence = 0
    for sim_hour, _, pid, offset, kind, payload in events:
        if kind == "vitals":
            sequence += 1
            payload = dict(payload)
            payload["sim_event_time"] = (SIM_EPOCH + pd.Timedelta(hours=sim_hour)).isoformat()
            payload["sim_admit_hour"] = admit[pid]
            yield sim_hour, kind, payload, sequence
            if duplicate_every and sequence % duplicate_every == 0:
                yield sim_hour, kind, payload, sequence
        else:
            yield sim_hour, kind, payload, sequence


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
    # Phase 2 historical replay with delayed outcomes
    parser.add_argument("--cohort", default=None, help="Phase 2: replay_w1 | replay_w2 (enables Phase 2 mode)")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--admissions-per-hour", type=int, default=5)
    parser.add_argument("--label-delay-hours", type=int, default=6)
    parser.add_argument("--outcomes-topic", default="icu.outcomes")
    parser.add_argument("--outcomes-dir", default=str(_ROOT / "data" / "phase2" / "outcomes" / "inbox"),
                        help="files sink: where outcome messages are written")
    args = parser.parse_args(argv)

    if args.cohort:
        return run_phase2(args)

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


def run_phase2(args) -> int:
    import json

    ids = phase2_patients(args.cohort, args.patients, args.seed)
    timelines = load_events(ids, Path(args.raw_dir), args.max_hours)
    total = sum(len(rows) for rows in timelines.values())
    print(f"Phase 2 replay: {len(ids)} patients from {args.cohort} (seed {args.seed}), {total} patient-hours, "
          f"{args.admissions_per_hour} admissions/sim-hour, labels released {args.label_delay_hours} h after "
          f"discharge -> {args.sink}")
    schedule = replay_schedule(timelines, args.admissions_per_hour, args.label_delay_hours,
                               args.duplicate_every, args.seed)
    sent = {"vitals": 0, "outcome": 0}
    started = time.time()
    if args.sink == "files":
        vitals_dir, outcome_dir = Path(args.out_dir), Path(args.outcomes_dir)
        vitals_dir.mkdir(parents=True, exist_ok=True)
        outcome_dir.mkdir(parents=True, exist_ok=True)
        current, vbuf, obuf = None, [], []

        def flush(hour):
            if vbuf:
                staging = vitals_dir / f".hour_{hour:05d}.jsonl.tmp"
                staging.write_text("\n".join(vbuf) + "\n", encoding="utf-8")
                staging.replace(vitals_dir / f"hour_{hour:05d}.jsonl")
            if obuf:
                (outcome_dir / f"outcomes_{hour:05d}.jsonl").write_text("\n".join(obuf) + "\n", encoding="utf-8")
            vbuf.clear()
            obuf.clear()

        for hour, kind, payload, sequence in schedule:
            if current is not None and hour != current:
                flush(current)
                time.sleep(args.hour_interval)
            current = hour
            if kind == "vitals":
                vbuf.append(to_json_event(payload, sequence))
            else:
                obuf.append(json.dumps(payload, separators=(",", ":")))
            sent[kind] += 1
        if current is not None:
            flush(current)
    else:
        from confluent_kafka import Producer

        ensure_topics(args.bootstrap, {args.topic: 4, args.alerts_topic: 1, args.outcomes_topic: 1})
        producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 20, "acks": "all"})
        current = None
        for hour, kind, payload, sequence in schedule:
            if current is not None and hour != current:
                producer.flush()
                if hour % 10 == 0:
                    print(f"  sim hour {hour}: {sent}", flush=True)
                time.sleep(args.hour_interval)
            current = hour
            if kind == "vitals":
                producer.produce(args.topic, key=payload[PATIENT_KEY], value=to_json_event(payload, sequence))
            else:
                producer.produce(args.outcomes_topic, key=payload["patient_id"],
                                 value=json.dumps(payload, separators=(",", ":")))
            producer.poll(0)
            sent[kind] += 1
        producer.flush()
    print(f"  done: {sent} in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
