"""Scaling benchmark: the same feature + inference workload at 1x/5x/10x/20x.

    python scripts/bigdata/benchmark_scaling.py --engine spark  --scales 1,5,10,20
    python scripts/bigdata/benchmark_scaling.py --engine pandas --scales 1
    # inside the cluster:
    docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \\
        python scripts/bigdata/benchmark_scaling.py --engine spark --scales 1,5 --label cluster

Workload (identical for both engines): Silver patient-hours -> 415-feature
float32 matrix with the frozen preprocessor -> frozen XGBoost model ->
probabilities. Nothing is trained.

Scale factor k means the corpus repeated k times with patient ids made
distinct (``p000001`` -> ``p000001_r03``). **This is replicated data, not
independent clinical data**: it measures how the engines handle more rows and
more patients, and says nothing new about model quality.

Fairness notes, recorded in every result:
* Pandas runs the frozen ``build_model_matrix`` in patient chunks, single
  process, because the whole corpus at once does not fit this machine's RAM.
* Spark at scale writes to the ``noop`` sink, so it measures computation, not
  disk; the Pandas path also writes nothing.
* Memory is the peak RSS summed over the process tree (driver, JVM, workers).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bigdata.monitoring import StageTimer  # noqa: E402

DEFAULT_MODEL = _ROOT / "artifacts" / "models" / "reference_baseline_v1"


def _silver_path(lake: str | None) -> str:
    from src.bigdata.lake import lake_root, zone_path

    return zone_path("silver", "patient_hours", lake or lake_root())


def run_spark(args, model, timer: StageTimer) -> dict:
    from pyspark.sql import functions as F

    from src.bigdata import features, inference
    from src.bigdata.monitoring import executor_summary
    from src.bigdata.schema import PATIENT_KEY, SPLIT_COLUMN, TIME_KEY, label_column
    from src.bigdata.session import get_spark

    spark = get_spark(f"sepsis-scaling-{args.label}", master=args.master, ui=True)
    silver = spark.read.parquet(_silver_path(args.lake_root)).drop(SPLIT_COLUMN).cache()
    base_rows = silver.count()
    base_patients = silver.select(PATIENT_KEY).distinct().count()
    results = []
    for scale in args.scales:
        if scale == 1:
            frame = silver
        else:
            replica = spark.range(scale).withColumnRenamed("id", "_replica")
            frame = silver.crossJoin(F.broadcast(replica)).withColumn(
                PATIENT_KEY,
                F.when(F.col("_replica") == 0, F.col(PATIENT_KEY))
                .otherwise(F.concat(F.col(PATIENT_KEY), F.lit("_r"), F.lpad(F.col("_replica").cast("string"), 2, "0"))),
            ).drop("_replica")
        gold = features.build_feature_frame(
            frame, model.fitted, model.config,
            keep=[PATIENT_KEY, F.col(TIME_KEY).cast("int").alias(TIME_KEY), "source",
                  F.lit("bench").alias(SPLIT_COLUMN), label_column()],
        )
        scored = inference.score_features(spark, gold, model)
        rows = base_rows * scale
        with timer.stage(f"spark_{scale}x", rows=rows, patients=base_patients * scale, scale=scale) as record:
            scored.write.format("noop").mode("overwrite").save()
        results.append(record)
    summary = executor_summary(spark)
    spark.stop()
    return {"engine": "spark", "base_rows": base_rows, "base_patients": base_patients,
            "results": results, "executors": summary}


def run_pandas(args, model, timer: StageTimer) -> dict:
    import numpy as np
    import pandas as pd
    import xgboost as xgb

    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.shared.math import sigmoid

    silver_dir = Path(_silver_path(args.lake_root))
    silver = pd.read_parquet(silver_dir).drop(columns=["dataset_split"], errors="ignore")
    base_rows, patients = len(silver), sorted(silver["patient_id"].unique())
    booster = xgb.Booster()
    booster.load_model(bytearray(model.model_bytes))
    by_patient = {pid: idx for pid, idx in silver.groupby("patient_id", sort=False).indices.items()}
    results = []
    for scale in args.scales:
        scored_rows = 0
        checksum = 0.0
        with timer.stage(f"pandas_{scale}x", rows=base_rows * scale, patients=len(patients) * scale,
                         scale=scale, chunk_patients=args.chunk_patients) as record:
            for replica in range(scale):
                for start in range(0, len(patients), args.chunk_patients):
                    chunk_ids = patients[start:start + args.chunk_patients]
                    chunk = silver.iloc[np.concatenate([by_patient[p] for p in chunk_ids])].copy()
                    if replica:
                        chunk["patient_id"] = chunk["patient_id"] + f"_r{replica:02d}"
                    built = build_model_matrix(chunk, model.fitted, model.config)
                    probabilities = sigmoid(booster.predict(
                        xgb.DMatrix(built.matrix, feature_names=built.feature_names), output_margin=True))
                    scored_rows += len(probabilities)
                    checksum += float(probabilities.sum())
            record["scored_rows"] = scored_rows
            record["probability_checksum"] = round(checksum, 4)
        results.append(record)
    return {"engine": "pandas", "base_rows": base_rows, "base_patients": len(patients), "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=["spark", "pandas"], required=True)
    parser.add_argument("--scales", default="1", help="Comma list of replication factors")
    parser.add_argument("--label", default=None)
    parser.add_argument("--lake-root", default=None)
    parser.add_argument("--master", default=None)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--chunk-patients", type=int, default=2000, help="Pandas patients per chunk")
    parser.add_argument("--report-dir", default=str(_ROOT / "reports" / "bigdata"))
    args = parser.parse_args(argv)
    args.scales = [int(s) for s in args.scales.split(",") if s.strip()]
    args.label = args.label or f"scaling_{args.engine}"

    import platform

    import psutil

    from src.bigdata.inference import load_frozen_model

    model = load_frozen_model(args.model_dir)
    timer = StageTimer()
    print(f"\nScaling benchmark '{args.label}' engine={args.engine} scales={args.scales}\n")
    body = run_spark(args, model, timer) if args.engine == "spark" else run_pandas(args, model, timer)
    report = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workload": "Silver -> 415 frozen features -> frozen XGBoost probabilities (no training, no disk sink)",
        "data_note": "Scale k = the corpus replicated k times with distinct patient ids. Replicated, not "
                     "independent clinical data.",
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "cpu_cores_physical": psutil.cpu_count(logical=False),
            "ram_total_gib": round(psutil.virtual_memory().total / 1024**3, 2),
            "ram_available_gib_at_start": round(psutil.virtual_memory().available / 1024**3, 2),
            "python": platform.python_version(),
        },
        **body,
        "stages": timer.stages,
        "total_seconds": timer.total_seconds(),
    }
    out = Path(args.report_dir) / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
