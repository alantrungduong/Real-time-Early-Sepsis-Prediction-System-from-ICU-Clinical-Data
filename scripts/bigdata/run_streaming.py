"""Spark Structured Streaming job: ICU events -> per-patient state -> scores + alerts.

    # Kafka (inside the Docker network):
    python scripts/bigdata/run_streaming.py --source kafka --run-seconds 300
    # A directory of JSON-lines files (tests, or no Kafka available):
    python scripts/bigdata/run_streaming.py --source files --input-dir data/stream_input --available-now

Two queries share one parsed event stream:

  bronze   every delivered event, duplicates included, with Kafka metadata
  scoring  per-patient state -> each accepted event is written once to Silver
           (validated, de-duplicated) and once to Gold (risk score); alerts go
           to Gold, to the ``sepsis.alerts`` topic, and to the serving directory
           the dashboard reads.

Every micro-batch is written under ``batch_id=<n>`` with overwrite, so a batch
replayed after a crash replaces its own output instead of appending a copy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bigdata import inference, streaming  # noqa: E402
from src.bigdata.lake import is_hdfs, lake_root, zone_path  # noqa: E402
from src.bigdata.monitoring import executor_summary  # noqa: E402
from src.bigdata.schema import PATIENT_KEY, TIME_KEY, clinical_columns, label_column  # noqa: E402
from src.bigdata.session import get_spark, is_windows  # noqa: E402

DEFAULT_MODEL = _ROOT / "artifacts" / "models" / "reference_baseline_v1"
CHECKPOINT_MANAGER = "org.apache.spark.sql.execution.streaming.checkpointing.FileSystemBasedCheckpointFileManager"


def _serving_default(root: str) -> str:
    if is_hdfs(root):
        # The dashboard runs on the host; the repository is mounted into every container.
        return "file:///opt/sepsis/data/lake/serving"
    return f"{root}/serving"


def _drain(query, max_wait_seconds: float = 300.0) -> bool:
    """Wait until ``query`` has no unread input and no trigger in flight.

    ``stop()`` interrupts a running micro-batch, leaving delivered events
    unscored until the next start, so a timed run drains first.
    ``processAllAvailable()`` cannot be used: with a processing-time state
    timeout Spark runs a no-data batch on every trigger, and that call then
    never returns.
    """
    deadline = time.time() + max_wait_seconds
    while query.isActive and time.time() < deadline:
        status = query.status
        if not status["isDataAvailable"] and not status["isTriggerActive"]:
            return True
        time.sleep(0.5)
    return False


def _resolve_phase2_model(model_uri: str):
    """Pin ``models:/<name>@<alias>`` (or a bundle directory) to ONE concrete version.

    Returns (model-like object, zipped bundle bytes, deployment record). The
    bundle is validated (feature contract, threshold) and smoke-tested before
    anything is broadcast.
    """
    import hashlib
    from types import SimpleNamespace

    import numpy as np

    from src.phase2 import registry
    from src.phase2.serving import SepsisModel

    if model_uri.startswith("models:/"):
        ref = model_uri.split("/", 2)[2] if model_uri.count("/") >= 2 else model_uri[len("models:/"):]
        ref = ref.split("@", 1)[1] if "@" in ref else ref.split("/")[-1]
        bundle_dir, info = registry.download_bundle(ref)
        version, run_id = info["version"], info["run_id"]
    else:
        bundle_dir, version, run_id = Path(model_uri), "local", None
    probe = SepsisModel.from_dir(bundle_dir)
    label = f"{probe.algorithm}-v{version}"
    served = SepsisModel.from_dir(bundle_dir, version=label)
    smoke = served.predict_proba(np.zeros((4, len(served.feature_names)), dtype=np.float32))
    if smoke.shape != (4,):
        raise RuntimeError("Smoke test failed: unexpected probability shape")
    payload = SepsisModel.dir_to_bytes(bundle_dir)
    model = SimpleNamespace(fitted=served.fitted, config=served.feature_config, threshold=served.threshold,
                            name=label, model_sha256=hashlib.sha256(payload).hexdigest())
    deployment = {"registered_model": registry.model_name(), "model_uri": model_uri,
                  "registered_version": str(version), "run_id": run_id, "algorithm": served.algorithm,
                  "threshold": served.threshold, "model_version_label": label,
                  "bundle_sha256": model.model_sha256, "smoke_test": "passed"}
    print(f"  pinned {model_uri} -> {label} (threshold {served.threshold})", flush=True)
    return model, payload, deployment


def run(args: argparse.Namespace) -> dict:
    root = args.lake_root or lake_root()
    serving = args.serving_dir or _serving_default(root)
    checkpoints = args.checkpoint_dir or f"{root}/_checkpoints/streaming/{args.label}"
    paths = {
        # One sub-directory per run label: a new label starts a new checkpoint,
        # whose batch ids restart at 0, so shared paths would overwrite the
        # earlier run's batch_id=<n> output.
        "bronze": zone_path("bronze", f"stream_events/run={args.label}", root),
        "silver": zone_path("silver", f"stream_events/run={args.label}", root),
        "gold_scores": zone_path("gold", f"stream_scores/run={args.label}", root),
        "gold_alerts": zone_path("gold", f"stream_alerts/run={args.label}", root),
        "serving_scores": f"{serving}/stream_scores",
        "serving_alerts": f"{serving}/stream_alerts",
    }

    extra = {"spark.sql.streaming.stateStore.stateSchemaCheck": "true"}
    if args.source == "kafka":
        extra["spark.jars.packages"] = os.environ.get(
            "SPARK_KAFKA_PACKAGE", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.3"
        )
    if is_windows():
        # FileContext-based checkpointing bypasses the Windows filesystem shim.
        extra["spark.sql.streaming.checkpointFileManagerClass"] = CHECKPOINT_MANAGER
    spark = get_spark(f"sepsis-stream-{args.label}", master=args.master, ui=True,
                      shuffle_partitions=args.partitions, extra_conf=extra)

    kind, deployment = "xgboost_booster", None
    if getattr(args, "model_uri", None):  # absent when callers build the Namespace themselves (Phase 1 tests)
        model, payload, deployment = _resolve_phase2_model(args.model_uri)
        kind = "bundle"
        model_bytes = spark.sparkContext.broadcast(payload)
    else:
        model = inference.load_frozen_model(args.model_dir)
        model_bytes = spark.sparkContext.broadcast(model.model_bytes)

    if args.source == "kafka":
        raw = (
            spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", args.bootstrap)
            .option("subscribe", args.topic)
            .option("startingOffsets", args.starting_offsets)  # only used when no checkpoint exists
            .option("failOnDataLoss", "false")
            .option("maxOffsetsPerTrigger", args.max_offsets)
            .load()
        )
    else:
        raw = spark.readStream.format("text").option("maxFilesPerTrigger", args.max_files).load(args.input_dir)
    events = streaming.parse_events(raw)

    batch_stats: list[dict] = []
    clinical_out = [c for c in clinical_columns() if c != TIME_KEY]

    def sink(batch, batch_id: int) -> None:
        from pyspark.sql import functions as F

        batch = batch.persist()
        n_rows = batch.count()
        if n_rows == 0:
            batch.unpersist()
            return
        suffix = f"batch_id={batch_id}"
        (batch.select(PATIENT_KEY, TIME_KEY, *clinical_out, label_column(), "late", "ingest_ts_ms")
         .write.mode("overwrite").parquet(f"{paths['silver']}/{suffix}"))
        scores = batch.select(PATIENT_KEY, TIME_KEY, label_column(), "risk_score", "prediction", "alert",
                              "late", "n_history", "ingest_ts_ms", "scored_at_ms", "model_version",
                              "HR", "O2Sat", "Temp", "SBP", "Resp")
        scores.write.mode("overwrite").parquet(f"{paths['gold_scores']}/{suffix}")
        alerts = batch.where(F.col("alert") == 1).select(
            PATIENT_KEY, TIME_KEY, "risk_score", "model_version", "scored_at_ms", "ingest_ts_ms"
        ).persist()
        n_alerts = alerts.count()
        if n_alerts:
            alerts.write.mode("overwrite").parquet(f"{paths['gold_alerts']}/{suffix}")
            if args.source == "kafka":
                (alerts.select(*streaming.alert_payload_columns()).write.format("kafka")
                 .option("kafka.bootstrap.servers", args.bootstrap).option("topic", args.alerts_topic).save())
        # Small copy for the dashboard, which runs on the host and cannot read HDFS.
        scores.write.mode("overwrite").parquet(f"{paths['serving_scores']}/{suffix}")
        if n_alerts:
            alerts.write.mode("overwrite").parquet(f"{paths['serving_alerts']}/{suffix}")
        latency = batch.select(
            F.percentile_approx(F.col("scored_at_ms") - F.col("ingest_ts_ms"), [0.5, 0.95]).alias("p"),
            F.max(F.col("scored_at_ms") - F.col("ingest_ts_ms")).alias("max"),
            F.sum("late").alias("late"),
        ).first()
        batch_stats.append({
            "batch_id": batch_id, "rows": n_rows, "alerts": n_alerts, "late_rows": int(latency["late"] or 0),
            "ingest_to_score_ms_p50": latency["p"][0] if latency["p"] else None,
            "ingest_to_score_ms_p95": latency["p"][1] if latency["p"] else None,
            "ingest_to_score_ms_max": latency["max"],
        })
        print(f"  batch {batch_id}: {n_rows} scored, {n_alerts} alerts, "
              f"ingest->score p50 {batch_stats[-1]['ingest_to_score_ms_p50']} ms", flush=True)
        alerts.unpersist()
        batch.unpersist()

    def trigger(writer):
        if args.available_now:
            return writer.trigger(availableNow=True)
        return writer.trigger(processingTime=f"{args.trigger_seconds} seconds")

    bronze_query = trigger(
        events.writeStream.format("parquet").option("path", paths["bronze"])
        .option("checkpointLocation", f"{checkpoints}/bronze").queryName("bronze_events")
    ).start()
    timeout = None if args.available_now else (args.timeout_minutes or None)
    scored = streaming.build_scoring_stream(events, model, model_bytes, timeout, kind)
    scoring_query = trigger(
        scored.writeStream.foreachBatch(sink).option("checkpointLocation", f"{checkpoints}/scoring")
        .queryName("patient_scoring")
    ).start()
    if deployment:
        # Only now is the version "deployed": loaded, validated, smoke-tested, queries running.
        from src.phase2.config import DEPLOYED_MODEL_FILE, write_json

        deployment.update({"deployed_at": datetime.now(timezone.utc).isoformat(), "streaming_label": args.label,
                           "source": args.source})
        write_json(DEPLOYED_MODEL_FILE, deployment)

    print(f"\nStreaming '{args.label}' source={args.source} master={spark.sparkContext.master}\n"
          f"  lake={root}\n  serving={serving}\n  checkpoints={checkpoints}\n", flush=True)
    if not args.available_now:
        # With startingOffsets=latest, events sent before a query has resolved its initial
        # offsets are never read. A query reports progress only after that resolution, so
        # wait for the first progress of BOTH queries before telling the operator to send.
        ready_deadline = time.time() + 180
        queries = (bronze_query, scoring_query)
        while (time.time() < ready_deadline and all(q.isActive for q in queries)
               and any(q.lastProgress is None for q in queries)):
            time.sleep(1)
        if all(q.lastProgress is not None for q in queries):
            print("  READY: Kafka offsets fixed for both queries - start the producer now", flush=True)
        else:
            print("  NOT READY after 180 s: queries have not reported progress; events sent now may be "
                  "missed with --starting-offsets latest", flush=True)
    started = time.time()
    try:
        if args.available_now:
            bronze_query.awaitTermination()
            scoring_query.awaitTermination()
        else:
            deadline = started + args.run_seconds if args.run_seconds else None
            while all(q.isActive for q in (bronze_query, scoring_query)):
                if deadline and time.time() >= deadline:
                    for query in (bronze_query, scoring_query):
                        _drain(query)
                    break
                time.sleep(2)
    finally:
        for query in (bronze_query, scoring_query):
            if query.isActive:
                query.stop()

    errors = {q.name: str(q.exception()) for q in (bronze_query, scoring_query) if q.exception()}
    progress = [p for p in scoring_query.recentProgress]
    state_rows = [op.get("numRowsTotal") for p in progress for op in p.get("stateOperators", [])]
    report = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "paths": paths,
        "checkpoints": checkpoints,
        "model": {"name": model.name, "sha256": model.model_sha256, "threshold": model.threshold},
        "run_seconds": round(time.time() - started, 1),
        "errors": errors,
        "batches": batch_stats,
        "rows_scored": sum(b["rows"] for b in batch_stats),
        "alerts": sum(b["alerts"] for b in batch_stats),
        "scoring_progress_tail": [
            {k: p.get(k) for k in ("batchId", "numInputRows", "inputRowsPerSecond", "processedRowsPerSecond")}
            | {"durationMs": p.get("durationMs", {}).get("triggerExecution")}
            for p in progress[-5:]
        ],
        "state_rows_last": state_rows[-1] if state_rows else None,
        "executors": executor_summary(spark),
    }
    spark.stop()
    out = Path(args.report_dir) / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  scored {report['rows_scored']} events, {report['alerts']} alerts in {report['run_seconds']} s"
          f"  errors={errors or 'none'}  ->  {out}")
    if errors:
        raise SystemExit(f"Streaming query failed: {errors}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="stream")
    parser.add_argument("--source", choices=["kafka", "files"], default="kafka")
    parser.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"))
    parser.add_argument("--topic", default="icu.vitals")
    parser.add_argument("--alerts-topic", default="sepsis.alerts")
    parser.add_argument("--input-dir", default=str(_ROOT / "data" / "stream_input"))
    parser.add_argument("--lake-root", default=None)
    parser.add_argument("--serving-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--model-uri", default=None,
                        help="Phase 2: models:/sepsis_prediction_model@champion (pinned at start) or a bundle dir")
    parser.add_argument("--master", default=None)
    parser.add_argument("--partitions", type=int, default=8, help="State partitions")
    parser.add_argument("--trigger-seconds", type=int, default=5)
    parser.add_argument("--available-now", action="store_true", help="Drain available input, then stop")
    parser.add_argument("--run-seconds", type=int, default=0, help="Stop after N seconds (0 = until killed)")
    parser.add_argument("--starting-offsets", choices=["earliest", "latest"], default="earliest",
                        help="Where a NEW run starts in the topic; a restarted run resumes from its checkpoint")
    parser.add_argument("--max-offsets", type=int, default=20000)
    parser.add_argument("--max-files", type=int, default=50)
    parser.add_argument("--timeout-minutes", type=float, default=30.0, help="Evict idle patients")
    parser.add_argument("--report-dir", default=str(_ROOT / "reports" / "bigdata"))
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
