"""Silver zone: typed, validated, canonically keyed patient-hours.

Rules, each mirroring the frozen Pandas path:

* Values are parsed to double; the literal ``NaN`` becomes SQL NULL. This is
  not cosmetic. Spark treats NaN as a value (it compares greater than every
  number, so ``max`` would return it), whereas Pandas treats NaN as missing.
  Every downstream window aggregate depends on that distinction.
* ``source`` (A/B) is derived from the patient id, exactly as
  ``silver_pipeline.classify_source`` does. It is provenance metadata and never
  becomes a model feature.
* Values are **not** clipped to physiological ranges. The frozen reference
  (``reference_baseline_v1``) was trained and evaluated on unclipped values, so
  clipping here would silently change model inputs. Out-of-range counts are
  reported instead.
* ``(patient_id, ICULOS)`` must be unique and present, and each file's own row
  order must already have strictly increasing ICULOS; violations fail the run.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.bigdata.schema import (
    PATIENT_ID_REGEX,
    PATIENT_KEY,
    SET_B_ID_FLOOR,
    SOURCE_COLUMN,
    SPLIT_COLUMN,
    TIME_KEY,
    UNASSIGNED_SPLIT,
    clinical_columns,
    label_column,
)

#: Same bounds as src/pipelines/processing/cleaning.PHYSIOLOGICAL_RANGES.
#: Reported, not applied - see the module docstring.
PHYSIOLOGICAL_RANGES = {"HR": (0.0, 300.0), "O2Sat": (21.0, 100.0), "Temp": (20.0, 50.0)}


class SilverValidationError(ValueError):
    """Raised when the Silver contract is violated."""


def _parse_double(column: str):
    value = F.col(column).cast("double")
    return F.when(F.isnan(value), F.lit(None).cast("double")).otherwise(value)


def classify_source_expr(patient_col: str = PATIENT_KEY):
    digits = F.regexp_extract(F.col(patient_col), r"^p([0-9]+)$", 1)
    return (
        F.when(digits == "", F.lit("unknown"))
        .when(digits.cast("long") >= SET_B_ID_FLOOR, F.lit("B"))
        .otherwise(F.lit("A"))
    )


def split_frame(spark: SparkSession, assignments) -> DataFrame:
    """Spark frame of ``patient_id -> dataset_split`` from the frozen split table."""
    rows = [(str(pid), str(split)) for pid, split in zip(assignments["patient_id"], assignments["split"])]
    return spark.createDataFrame(rows, f"{PATIENT_KEY} string, {SPLIT_COLUMN} string")


def bronze_to_silver(bronze: DataFrame, splits: DataFrame | None = None) -> DataFrame:
    """Typed Silver rows, still carrying ``ingest_row_id`` for validation."""
    label = label_column()
    typed = bronze.select(
        F.col(PATIENT_KEY),
        classify_source_expr().alias(SOURCE_COLUMN),
        *[_parse_double(column).alias(column) for column in clinical_columns()],
        F.col(label).cast("int").alias(label),
        F.col("ingest_row_id"),
    )
    if splits is None:
        return typed.withColumn(SPLIT_COLUMN, F.lit(UNASSIGNED_SPLIT))
    joined = typed.join(F.broadcast(splits), on=PATIENT_KEY, how="left")
    return joined.withColumn(SPLIT_COLUMN, F.coalesce(F.col(SPLIT_COLUMN), F.lit(UNASSIGNED_SPLIT)))


def validate_silver(silver: DataFrame, *, strict: bool = True) -> dict[str, Any]:
    """Data-quality report for a Silver frame; raises on hard violations if ``strict``."""
    label = label_column()
    file_order = Window.partitionBy(PATIENT_KEY).orderBy("ingest_row_id")
    checked = silver.withColumn("_prev_time", F.lag(TIME_KEY).over(file_order))

    aggregates = [
        F.count(F.lit(1)).alias("n_rows"),
        F.countDistinct(PATIENT_KEY).alias("n_patients"),
        F.sum((~F.col(PATIENT_KEY).rlike(PATIENT_ID_REGEX)).cast("int")).alias("bad_patient_ids"),
        F.sum(F.col(TIME_KEY).isNull().cast("int")).alias("null_iculos"),
        F.sum((~F.col(label).isin(0, 1) | F.col(label).isNull()).cast("int")).alias("bad_labels"),
        F.sum((F.col(TIME_KEY) <= F.col("_prev_time")).cast("int")).alias("non_increasing_in_file"),
        F.sum(F.col(label)).alias("septic_rows"),
    ]
    for column, (low, high) in PHYSIOLOGICAL_RANGES.items():
        outside = F.col(column).isNotNull() & ~F.col(column).between(low, high)
        aggregates.append(F.sum(outside.cast("int")).alias(f"outside_range__{column}"))
    for column in clinical_columns():
        aggregates.append(F.avg(F.col(column).isNull().cast("double")).alias(f"missing__{column}"))
    row = checked.agg(*aggregates).first().asDict()

    duplicates = (
        silver.groupBy(PATIENT_KEY, TIME_KEY).count().where(F.col("count") > 1).count()
    )
    by_source = {r[SOURCE_COLUMN]: r["count"] for r in silver.groupBy(SOURCE_COLUMN).count().collect()}
    by_split = {
        r[SPLIT_COLUMN]: r["n"]
        for r in silver.groupBy(SPLIT_COLUMN).agg(F.countDistinct(PATIENT_KEY).alias("n")).collect()
    }

    report = {
        "n_rows": int(row["n_rows"]),
        "n_patients": int(row["n_patients"]),
        "septic_rows": int(row["septic_rows"] or 0),
        "rows_by_source": by_source,
        "patients_by_split": by_split,
        "violations": {
            "bad_patient_ids": int(row["bad_patient_ids"] or 0),
            "null_iculos": int(row["null_iculos"] or 0),
            "bad_labels": int(row["bad_labels"] or 0),
            "duplicate_keys": int(duplicates),
            "non_increasing_iculos_in_file_order": int(row["non_increasing_in_file"] or 0),
        },
        "outside_physiological_range_retained": {
            column: int(row[f"outside_range__{column}"] or 0) for column in PHYSIOLOGICAL_RANGES
        },
        "missing_fraction": {
            column: round(float(row[f"missing__{column}"]), 6) for column in clinical_columns()
        },
    }
    failed = {name: count for name, count in report["violations"].items() if count}
    report["passed"] = not failed
    if strict and failed:
        raise SilverValidationError(f"Silver contract violated: {failed}")
    return report


def finalize_silver(silver: DataFrame, partitions: int) -> DataFrame:
    """Drop ingest bookkeeping and lay rows out by patient, in key order."""
    return (
        silver.drop("ingest_row_id")
        .repartition(partitions, PATIENT_KEY)
        .sortWithinPartitions(PATIENT_KEY, TIME_KEY)
    )


def write_silver(silver: DataFrame, path: str) -> None:
    silver.write.mode("overwrite").partitionBy(SPLIT_COLUMN).parquet(path)
