"""End-to-end PySpark batch pipeline: raw PSV -> Bronze -> Silver -> Gold -> scores.

    python scripts/bigdata/run_batch_pipeline.py --label spark_local_1x
    python scripts/bigdata/run_batch_pipeline.py --stages gold,score,evaluate --label rerun
    SPARK_MASTER=spark://spark-master:7077 SEPSIS_LAKE_ROOT=hdfs://namenode:9000/sepsis \\
        python scripts/bigdata/run_batch_pipeline.py --label cluster_1x

Each stage reads the previous zone back from storage rather than reusing an
in-memory frame, so every stage is independently re-runnable and its timing is
the cost of that stage alone.

The evaluate stage scores the frozen hold-out with the frozen model and
compares the result with the metrics recorded when that model was frozen. This
is a reproduction check, not a model selection step: nothing is tuned.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bigdata import bronze, features, inference, silver  # noqa: E402
from src.bigdata.lake import lake_root, zone_path  # noqa: E402
from src.bigdata.monitoring import StageTimer, executor_summary  # noqa: E402
from src.bigdata.schema import PATIENT_KEY, SPLIT_COLUMN, TIME_KEY, label_column  # noqa: E402
from src.bigdata.session import get_spark  # noqa: E402

STAGES = ("bronze", "silver", "gold", "score", "evaluate")
DEFAULT_MODEL = _ROOT / "artifacts" / "models" / "reference_baseline_v1"
DEFAULT_REPORTS = _ROOT / "reports" / "bigdata"


def _java_version() -> str:
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=30)
        return (out.stderr or out.stdout).splitlines()[0]
    except Exception as error:  # noqa: BLE001
        return f"unknown ({error})"


def _environment(spark) -> dict:
    import psutil

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gib": round(psutil.virtual_memory().total / 1024**3, 2),
        "ram_available_gib_at_start": round(psutil.virtual_memory().available / 1024**3, 2),
        "python": platform.python_version(),
        "spark": spark.version,
        "java": _java_version(),
        "spark_master": spark.sparkContext.master,
        "default_parallelism": spark.sparkContext.defaultParallelism,
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
    }


def _split_assignments():
    from src.pipelines.splits.holdout import load_split
    from src.pipelines.config import load_config, resolve_project_path

    config = load_config()
    table, metadata = load_split(
        resolve_project_path(config["holdout"]["manifest_dir"]), config["holdout"]["split_version"]
    )
    return table, metadata


def _raw_source(raw_dir: str, sample: int | None):
    if raw_dir.startswith(("hdfs://", "file://")):
        if sample:
            raise SystemExit("--sample-patients is only supported for a local --raw-dir")
        return raw_dir
    raw_dir = Path(raw_dir)
    if not sample:
        return raw_dir.resolve().as_posix()
    files = sorted(raw_dir.rglob("*.psv"), key=lambda p: p.stem)
    step = max(1, len(files) // sample)
    return [path.resolve().as_posix() for path in files[::step][:sample]]


def run(args: argparse.Namespace) -> dict:
    stages = [stage.strip() for stage in args.stages.split(",") if stage.strip()]
    unknown = sorted(set(stages) - set(STAGES))
    if unknown:
        raise SystemExit(f"Unknown stages: {unknown}")

    spark = get_spark(f"sepsis-batch-{args.label}", master=args.master, ui=True)
    root = args.lake_root or lake_root()
    paths = {
        "bronze": zone_path("bronze", "physionet_raw", root),
        "silver": zone_path("silver", "patient_hours", root),
        "gold_features": zone_path("gold", "features_v1", root),
        "gold_predictions": zone_path("gold", "predictions_v1", root),
    }
    model = inference.load_frozen_model(args.model_dir)
    timer = StageTimer()
    result: dict = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": _environment(spark),
        "lake": paths,
        "model": {"name": model.name, "sha256": model.model_sha256, "threshold": model.threshold,
                  "n_features": len(model.feature_names)},
        "stages_requested": stages,
        "sample_patients": args.sample_patients,
    }
    print(f"\nPySpark batch pipeline '{args.label}'  master={spark.sparkContext.master}  lake={root}\n")

    if "bronze" in stages:
        with timer.stage("bronze_ingest") as record:
            source = _raw_source(args.raw_dir, args.sample_patients)
            raw = bronze.read_raw_psv(spark, source, batch_id=args.label)
            bronze.write_bronze(raw, paths["bronze"])
            written = spark.read.parquet(paths["bronze"])
            record["rows"] = written.count()
            record["files"] = written.select("source_file").distinct().count()

    if "silver" in stages:
        with timer.stage("silver_transform") as record:
            table, split_metadata = _split_assignments()
            typed = silver.bronze_to_silver(
                spark.read.parquet(paths["bronze"]), silver.split_frame(spark, table)
            )
            quality = silver.validate_silver(typed, strict=True)
            silver.write_silver(silver.finalize_silver(typed, args.partitions), paths["silver"])
            record["rows"] = quality["n_rows"]
            record["patients"] = quality["n_patients"]
        result["silver_quality"] = quality
        result["split"] = {k: split_metadata[k] for k in ("split_version", "seed", "assignment_sha256")}

    if "gold" in stages:
        with timer.stage("gold_features") as record:
            frame = spark.read.parquet(paths["silver"])
            gold = features.build_feature_frame(
                frame, model.fitted, model.config,
                keep=[PATIENT_KEY, features.F.col(TIME_KEY).cast("int").alias(TIME_KEY), "source",
                      SPLIT_COLUMN, label_column()],
            )
            (gold.write.mode("overwrite").option("compression", "zstd")
             .partitionBy(SPLIT_COLUMN).parquet(paths["gold_features"]))
            record["rows"] = spark.read.parquet(paths["gold_features"]).count()

    if "score" in stages:
        with timer.stage("gold_inference") as record:
            gold = spark.read.parquet(paths["gold_features"])
            scored = inference.score_features(spark, gold, model)
            scored.write.mode("overwrite").partitionBy(SPLIT_COLUMN).parquet(paths["gold_predictions"])
            record["rows"] = spark.read.parquet(paths["gold_predictions"]).count()

    if "evaluate" in stages:
        with timer.stage("holdout_evaluation") as record:
            holdout = (
                spark.read.parquet(paths["gold_predictions"])
                .where(features.F.col(SPLIT_COLUMN) == "holdout")
                .toPandas()
            )
            record["rows"] = len(holdout)
            metrics = inference.evaluate_predictions(holdout, model.threshold)
        frozen = json.loads((Path(args.model_dir) / "metrics.json").read_text(encoding="utf-8"))
        comparison = {}
        for cohort in ("Full", "SetA", "SetB"):
            for metric in ("AUROC", "AUPRC", "Utility"):
                if cohort in metrics and metric in metrics[cohort] and cohort in frozen:
                    comparison[f"{cohort}.{metric}"] = {
                        "spark": metrics[cohort][metric],
                        "frozen_pandas": frozen[cohort][metric],
                        "abs_diff": abs(metrics[cohort][metric] - frozen[cohort][metric]),
                    }
        result["holdout_metrics"] = metrics
        result["frozen_metric_comparison"] = comparison
        result["reproduces_frozen_metrics_exactly"] = all(v["abs_diff"] == 0.0 for v in comparison.values())
        full = metrics["Full"]
        print(f"\n  HOLD-OUT  AUROC={full['AUROC']:.6f}  AUPRC={full['AUPRC']:.6f}  "
              f"Utility={full['Utility']:.6f}  (frozen AUPRC={frozen['Full']['AUPRC']:.6f}, "
              f"Utility={frozen['Full']['Utility']:.6f})")
        print(f"  reproduces frozen metrics exactly: {result['reproduces_frozen_metrics_exactly']}")

    result["executors"] = executor_summary(spark)
    result["stages"] = timer.stages
    result["total_seconds"] = timer.total_seconds()
    spark.stop()

    out = Path(args.report_dir) / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\n  TOTAL {result['total_seconds']:,.1f}s  ->  {out}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="Run label; names the report file")
    parser.add_argument("--stages", default=",".join(STAGES), help=f"Comma list from {STAGES}")
    parser.add_argument("--raw-dir", default=str(_ROOT / "data" / "raw"))
    parser.add_argument("--lake-root", default=None, help="Overrides SEPSIS_LAKE_ROOT")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--master", default=None, help="Overrides SPARK_MASTER")
    parser.add_argument("--partitions", type=int, default=24, help="Silver output partitions")
    parser.add_argument("--sample-patients", type=int, default=None, help="Evenly spaced subset, for quick runs")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORTS))
    args = parser.parse_args(argv)
    started = time.time()
    run(args)
    print(f"  wall {time.time() - started:,.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
