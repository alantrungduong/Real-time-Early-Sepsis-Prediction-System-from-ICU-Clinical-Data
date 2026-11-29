"""Phase 2 Gold: refit the preprocessor on Phase 2 TRAIN patients, rebuild Gold on HDFS,
and export the training / evaluation snapshots that every model trains from.

    # inside the Docker network (driver in spark-client, executors on the workers):
    docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
        python scripts/phase2/build_gold_p2.py

Data flow (all reads/writes of zones go through SEPSIS_LAKE_ROOT, i.e. HDFS on the cluster):

    HDFS silver/patient_hours ──(fit on train subsample only)──► preprocessor p2
    HDFS silver/patient_hours ──(Spark window features, p2 preprocessor)──► HDFS gold/features_p2
    HDFS gold/features_p2 ──(filter by cohort)──► snapshot Parquet (bind-mounted data/phase2/snapshots)

The 415-feature contract (names and order) is asserted equal to the Phase 1
contract; only the fitted statistics change.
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

from src.bigdata import features  # noqa: E402
from src.bigdata.inference import load_frozen_model  # noqa: E402
from src.bigdata.lake import lake_root, zone_path  # noqa: E402
from src.bigdata.monitoring import StageTimer, executor_summary  # noqa: E402
from src.bigdata.schema import PATIENT_KEY, SPLIT_COLUMN, TIME_KEY, label_column  # noqa: E402
from src.bigdata.session import get_spark  # noqa: E402
from src.phase2 import splits  # noqa: E402
from src.phase2.config import (  # noqa: E402
    PREPROCESSOR_DIR, REPORT_DIR, SNAPSHOT_DIR, git_commit, load_phase2_config, sha256_json, write_json,
)

REFERENCE_MODEL = _ROOT / "artifacts" / "models" / "reference_baseline_v1"


def fit_phase2_preprocessor(spark, silver, split_frame, cfg) -> tuple[object, dict, dict]:
    import pandas as pd

    from src.pipelines.config import load_config, load_schema
    from src.pipelines.processing.feature_builder import canonicalize_patient_frame
    from src.pipelines.processing.preprocessor import fit_preprocessor

    train_ids = splits.cohort_ids(split_frame, splits.TRAIN)
    fit_ids = splits.deterministic_subsample(
        train_ids, int(cfg["preprocessing"]["fit_subsample_patients"]), int(cfg["seed"]), "preproc_fit")
    ids_df = spark.createDataFrame([(p,) for p in fit_ids], f"{PATIENT_KEY} string")
    rows = silver.join(ids_df, PATIENT_KEY, "inner").drop(SPLIT_COLUMN).toPandas()
    rows = canonicalize_patient_frame(rows)
    if set(rows[PATIENT_KEY]) - set(train_ids):
        raise RuntimeError("Preprocessor fit frame contains a non-train patient")

    base = load_config()
    reference = load_frozen_model(REFERENCE_MODEL)
    config = {"preprocessing": base["preprocessing"], "features": dict(reference.config["features"])}
    fitted = fit_preprocessor(rows, config, load_schema())
    if list(fitted.feature_columns) != list(reference.fitted.feature_columns):
        raise RuntimeError("Phase 2 preprocessor changed the 83-column feature contract")
    manifest = {
        "preprocessing_version": cfg["preprocessing"]["version"],
        "fit_cohort": "train",
        "fit_patients": len(fit_ids),
        "fit_rows": int(len(rows)),
        "fit_patient_ids_sha256": sha256_json(fit_ids),
        "log_columns": list(fitted.log_columns),
        "n_feature_columns": len(fitted.feature_columns),
        "same_feature_contract_as_phase1": True,
    }
    return fitted, config, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot-id", default="cycle0")
    parser.add_argument("--skip-gold", action="store_true", help="Reuse an existing gold/features_p2")
    args = parser.parse_args(argv)

    cfg = load_phase2_config()
    split_frame, split_meta = splits.load_phase2_split()
    spark = get_spark("sepsis-phase2-gold", ui=True)
    root = lake_root()
    silver_path = zone_path("silver", "patient_hours", root)
    gold_path = zone_path("gold", "features_p2", root)
    pre_dir = PREPROCESSOR_DIR / cfg["preprocessing"]["version"]
    timer = StageTimer()
    report: dict = {"generated_at": datetime.now(timezone.utc).isoformat(), "lake_root": root,
                    "silver": silver_path, "gold": gold_path, "spark_master": spark.sparkContext.master,
                    "split_version": split_meta["split_version"],
                    "split_sha256": split_meta["assignment_sha256"], "git_commit": git_commit()}

    from pyspark.sql import functions as F

    silver = spark.read.parquet(silver_path)
    cohorts = spark.createDataFrame(
        [(p, c) for p, c in zip(split_frame["patient_id"], split_frame["p2_cohort"])],
        f"{PATIENT_KEY} string, p2_cohort string")

    from src.pipelines.processing.preprocessor import FittedPreprocessor

    if not args.skip_gold:
        with timer.stage("fit_preprocessor_train_only") as record:
            fitted, config, fit_manifest = fit_phase2_preprocessor(spark, silver, split_frame, cfg)
            record["rows"] = fit_manifest["fit_rows"]
        reference = load_frozen_model(REFERENCE_MODEL)
        write_json(pre_dir / "preprocessor.json", fitted.to_dict())
        write_json(pre_dir / "feature_config.json", config)
        write_json(pre_dir / "feature_schema.json", {"columns": reference.feature_names})
        write_json(pre_dir / "fit_manifest.json", fit_manifest)
        report["preprocessor"] = fit_manifest

        with timer.stage("gold_features_p2") as record:
            frame = silver.join(F.broadcast(cohorts), PATIENT_KEY, "inner")
            gold = features.build_feature_frame(
                frame, fitted, config,
                keep=[PATIENT_KEY, F.col(TIME_KEY).cast("int").alias(TIME_KEY), "source", "p2_cohort",
                      label_column()])
            (gold.write.mode("overwrite").option("compression", "zstd")
             .partitionBy("p2_cohort").parquet(gold_path))
            written = spark.read.parquet(gold_path)
            record["rows"] = written.count()
    else:
        fitted = FittedPreprocessor.from_dict(json.loads((pre_dir / "preprocessor.json").read_text()))
        config = json.loads((pre_dir / "feature_config.json").read_text())

    feature_names = json.loads((pre_dir / "feature_schema.json").read_text())["columns"]
    schema_hash = sha256_json(feature_names)
    gold = spark.read.parquet(gold_path)
    by_cohort = {r["p2_cohort"]: r["count"] for r in gold.groupBy("p2_cohort").count().collect()}
    report["gold_rows_by_cohort"] = by_cohort

    # ---------------- snapshots (cycle 0)
    train_ids = splits.deterministic_subsample(
        splits.cohort_ids(split_frame, splits.TRAIN), int(cfg["training"]["train_subsample_patients"]),
        int(cfg["seed"]), "train_subsample")
    snap_dir = SNAPSHOT_DIR / args.snapshot_id
    parts = {
        "train": ("train", train_ids, True),
        "calibration": ("calibration", None, True),
        "promotion": ("promotion", None, True),
        "holdout": ("holdout", None, True),
        # Replay cohorts are exported WITHOUT labels: labels may only enter a
        # later snapshot through the delayed-outcome ledger.
        "replay_pool": (None, None, False),
    }
    snapshot_parts = {}
    with timer.stage("export_snapshots") as record:
        total = 0
        for part, (cohort, ids, with_label) in parts.items():
            if cohort:
                selected = gold.where(F.col("p2_cohort") == cohort)
            else:
                selected = gold.where(F.col("p2_cohort").startswith("replay_"))
            if ids is not None:
                ids_df = spark.createDataFrame([(p,) for p in ids], f"{PATIENT_KEY} string")
                selected = selected.join(F.broadcast(ids_df), PATIENT_KEY, "inner")
            columns = [PATIENT_KEY, TIME_KEY, "source", "p2_cohort", "features"]
            if with_label:
                columns.insert(4, label_column())
            out = selected.select(*columns).repartition(4).sortWithinPartitions(PATIENT_KEY, TIME_KEY)
            # Explicit file:// URI: the snapshot lands on the bind-mounted repo,
            # never on the lake's default filesystem.
            out.write.mode("overwrite").parquet((snap_dir / part).resolve().as_uri())
            stats = selected.agg(F.count(F.lit(1)).alias("rows"), F.countDistinct(PATIENT_KEY).alias("patients"),
                                 *([F.sum(label_column()).alias("positive_rows")] if with_label else [])).first()
            snapshot_parts[part] = {k: int(stats[k]) for k in stats.asDict()} | {"has_labels": with_label}
            total += snapshot_parts[part]["rows"]
        record["rows"] = total

    manifest = {
        "snapshot_id": args.snapshot_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_gold_path": gold_path,
        "source_is_hdfs": gold_path.startswith("hdfs://"),
        "dataset_version": cfg["dataset_version"],
        "split_version": split_meta["split_version"],
        "split_sha256": split_meta["assignment_sha256"],
        "preprocessing_version": cfg["preprocessing"]["version"],
        "feature_schema_sha256": schema_hash,
        "n_features": len(feature_names),
        "train_subsample_patients": len(train_ids),
        "train_patient_ids_sha256": sha256_json(train_ids),
        "parts": snapshot_parts,
        "git_commit": report["git_commit"],
    }
    write_json(snap_dir / "manifest.json", manifest)
    report["snapshot"] = manifest
    report["executors"] = executor_summary(spark)
    report["stages"] = timer.stages
    report["total_seconds"] = timer.total_seconds()
    spark.stop()
    write_json(REPORT_DIR / "gold_p2_build.json", {k: v for k, v in report.items()})
    print(json.dumps({"parts": snapshot_parts, "gold_rows_by_cohort": by_cohort,
                      "total_seconds": report["total_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
