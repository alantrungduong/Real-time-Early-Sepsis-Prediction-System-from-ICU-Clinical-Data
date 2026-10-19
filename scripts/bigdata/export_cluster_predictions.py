"""Copy the cluster's hold-out predictions from HDFS to a local Parquet directory.

    docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \\
        python scripts/bigdata/export_cluster_predictions.py

``verify_stream_vs_batch.py`` must compare streamed scores with batch scores
computed on the same platform: numpy's float32 ``exp`` differs by ~1 ulp
between its Windows and Linux builds (reports/bigdata/cross_platform_numeric.json),
so cluster stream scores are checked against cluster batch scores.
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="hdfs://namenode:8020/sepsis/gold/predictions_v1")
    parser.add_argument("--target", default="file:///opt/sepsis/.spark_tmp/cluster_predictions_holdout")
    args = parser.parse_args(argv)
    spark = SparkSession.builder.master("local[2]").appName("export-cluster-predictions").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    frame = spark.read.parquet(args.source).where("dataset_split = 'holdout'")
    frame.select("patient_id", "ICULOS", "risk_score", "prediction").coalesce(4).write.mode("overwrite").parquet(
        args.target)
    print(f"exported {spark.read.parquet(args.target).count()} hold-out predictions to {args.target}")
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
