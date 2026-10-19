"""Collect the facts the final report cites, into reports/bigdata/evidence_*.json.

    python scripts/bigdata/collect_evidence.py host      # hardware, OS, disks
    python scripts/bigdata/collect_evidence.py lake      # size of each local lake zone
    python scripts/bigdata/collect_evidence.py builder   # streaming feature-builder latency
    python scripts/bigdata/collect_evidence.py cluster   # HDFS, Spark workers, Kafka offsets (stack must be up)
    python scripts/bigdata/collect_evidence.py producer  # event counts of the documented replays

Each sub-command overwrites only its own file, so a claim in the report can be
re-checked without re-running a benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

REPORTS = _ROOT / "reports" / "bigdata"
NAMENODE, KAFKA = "sepsis-bigdata-namenode-1", "sepsis-bigdata-kafka-1"


def _run(command: list[str], timeout: int = 120) -> str:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}  # Git Bash would rewrite /opt/... paths
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    return (result.stdout or "") + (result.stderr or "")


def host() -> dict:
    import psutil

    facts = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gib": round(psutil.virtual_memory().total / 1024**3, 2),
        "python": platform.python_version(),
    }
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,"
                    "@{n='SizeGiB';e={[math]::Round($_.Size/1GB)}} | ConvertTo-Json"])
        try:
            disks = json.loads(out)
            facts["physical_disks"] = disks if isinstance(disks, list) else [disks]
        except json.JSONDecodeError:
            facts["physical_disks"] = out.strip()
    return facts


def lake() -> dict:
    root = _ROOT / "data" / "lake"

    def size(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.name.endswith(".crc"))

    raw = _ROOT / "data" / "raw"
    zones = {}
    for zone in ("bronze", "silver", "gold"):
        for dataset in sorted(p for p in (root / zone).glob("*") if p.is_dir()):
            zones[f"{zone}/{dataset.name}"] = {"bytes": size(dataset), "mib": round(size(dataset) / 1024**2, 1)}
    raw_bytes = size(raw)
    return {"raw_psv": {"files": sum(1 for _ in raw.rglob("*.psv")), "bytes": raw_bytes,
                        "mib": round(raw_bytes / 1024**2, 1)},
            "zones": zones,
            "note": "Local lake from the spark_local_1x run (Parquet, Spark default snappy; Gold features zstd)."}


def builder(n_patients: int = 200) -> dict:
    """Per-patient latency of the streaming builder vs the batch builder on one patient."""
    import numpy as np
    import pandas as pd

    from src.bigdata.inference import load_frozen_model
    from src.bigdata.patient_features import patient_feature_matrix
    from src.bigdata.schema import data_schema
    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.pipelines.processing.silver_pipeline import _read_patient

    model = load_frozen_model(_ROOT / "artifacts" / "models" / "reference_baseline_v1")
    files = sorted((_ROOT / "data" / "raw").rglob("*.psv"), key=lambda p: p.stem)
    chosen = files[:: max(1, len(files) // n_patients)][:n_patients]
    frames = [_read_patient(p, data_schema()).sort_values("ICULOS").reset_index(drop=True) for p in chosen]

    single, batch_one, mismatched = [], [], 0
    for frame in frames:
        start = time.perf_counter()
        fast = patient_feature_matrix(frame, model.fitted, model.config)
        single.append(time.perf_counter() - start)
        start = time.perf_counter()
        slow = build_model_matrix(frame, model.fitted, model.config).matrix
        batch_one.append(time.perf_counter() - start)
        mismatched += int((fast != slow).sum())
    ms = lambda values: {"median": round(1000 * float(np.median(values)), 1),  # noqa: E731
                         "p95": round(1000 * float(np.percentile(values, 95)), 1)}
    rows = sum(len(f) for f in frames)
    return {
        "patients": len(frames), "rows": rows,
        "streaming_builder_ms_per_patient": ms(single),
        "batch_builder_on_one_patient_ms": ms(batch_one),
        "cells_differing_between_the_two": mismatched,
        "note": "Each call rebuilds the patient's whole stay, as the streaming state function does.",
    }


def cluster() -> dict:
    facts: dict = {}
    report = _run(["docker", "exec", NAMENODE, "hdfs", "dfsadmin", "-report"])
    facts["hdfs_live_datanodes"] = next((l.strip() for l in report.splitlines() if "Live datanodes" in l), None)
    facts["hdfs_datanodes"] = [l.split("Name:")[1].strip() for l in report.splitlines() if l.startswith("Name:")]
    du = _run(["docker", "exec", NAMENODE, "hdfs", "dfs", "-du", "-s", "-h",
               "/sepsis/landing/physionet", "/sepsis/bronze/*", "/sepsis/silver/*", "/sepsis/gold/*"])
    facts["hdfs_du"] = [" ".join(l.split()) for l in du.splitlines() if l.strip().startswith(tuple("0123456789"))]
    try:
        with urllib.request.urlopen("http://localhost:8080/json/", timeout=10) as response:
            master = json.loads(response.read())
        facts["spark_master"] = {"status": master["status"], "cores": master["cores"],
                                 "workers": [{"host": w["host"], "state": w["state"], "cores": w["cores"],
                                              "memory_mb": w["memory"]} for w in master["workers"]]}
    except Exception as error:  # noqa: BLE001
        facts["spark_master"] = f"unreachable: {error}"
    offsets = _run(["docker", "exec", KAFKA, "/opt/kafka/bin/kafka-get-offsets.sh", "--bootstrap-server",
                    "localhost:9092", "--topic-partitions",
                    "icu.vitals:0,icu.vitals:1,icu.vitals:2,icu.vitals:3,sepsis.alerts:0"])
    parsed = {}
    for line in offsets.splitlines():
        parts = line.strip().split(":")
        if len(parts) == 3 and parts[2].isdigit():
            parsed[f"{parts[0]}:{parts[1]}"] = int(parts[2])
    fsck = _run(["docker", "exec", NAMENODE, "hdfs", "fsck", "/sepsis"], timeout=300)
    keys = ("Status", "Total blocks", "Under-replicated blocks", "Default replication factor",
            "Average block replication", "Missing blocks")
    facts["hdfs_fsck"] = [" ".join(l.split()) for l in fsck.splitlines() if l.strip().startswith(keys)]
    facts["kafka_end_offsets"] = parsed
    facts["kafka_totals"] = {
        "icu.vitals": sum(v for k, v in parsed.items() if k.startswith("icu.vitals")),
        "sepsis.alerts": sum(v for k, v in parsed.items() if k.startswith("sepsis.alerts")),
    }
    return facts


def producer() -> dict:
    """Recount the events each documented replay produced. The producer is
    deterministic (fixed patient order, fixed fault-injection rules), so this
    reproduces the counts without Kafka."""
    from scripts.bigdata.stream_producer import holdout_patients, interleave, load_events

    raw = _ROOT / "data" / "raw"
    ids = holdout_patients(140)
    runs = {
        "cluster_phase1": dict(ids=ids[:100], max_hours=48, duplicate_every=50, late_every=37),
        "cluster_phase2": dict(ids=ids[100:140] + ids[:5], max_hours=48, duplicate_every=50, late_every=37),
        "demo_rehearsal": dict(ids=ids[:30], max_hours=36, duplicate_every=40, late_every=0),
    }
    counts = {}
    for name, run in runs.items():
        timelines = load_events(run["ids"], raw, run["max_hours"])
        events = list(interleave(timelines, run["late_every"], run["duplicate_every"]))
        unique = {(e[0], e[1]["patient_id"], e[1]["ICULOS"]) for e in events}
        counts[name] = {"patients": len(run["ids"]), "events_sent": len(events),
                        "unique_patient_hours": len({(p, h) for _, p, h in unique}),
                        "injected_duplicates": len(events) - len(unique), **{k: v for k, v in run.items() if k != "ids"}}
    resent = load_events(ids[:5], raw, 48)
    counts["cluster_phase2"]["hours_of_resent_patients"] = sum(len(v) for v in resent.values())
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["host", "lake", "builder", "cluster", "producer"])
    parser.add_argument("--label", default=None, help="Output name (default evidence_<what>)")
    args = parser.parse_args(argv)
    payload = {"host": host, "lake": lake, "builder": builder, "cluster": cluster, "producer": producer}[args.what]()
    payload = {"collected_at": datetime.now(timezone.utc).isoformat(), **payload}
    out = REPORTS / f"{args.label or 'evidence_' + args.what}.json"
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
