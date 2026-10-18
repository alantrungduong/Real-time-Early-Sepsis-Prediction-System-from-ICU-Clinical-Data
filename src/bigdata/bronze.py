"""Bronze zone: the raw PhysioNet PSV files, ingested as-is with lineage.

Every value is kept as the exact string written in the file (``"NaN"``
included), so Bronze can always be re-parsed if the Silver rules change. The
only additions are where each row came from:

* ``patient_id``      - the file stem, exactly as the Pandas reader derives it
* ``raw_set``         - ``training_setA`` / ``training_setB`` from the path
* ``source_file``     - full file URI
* ``ingest_row_id``   - increasing in file order, so Silver can verify that the
                        file's own row order already had strictly increasing ICULOS
* ``ingest_batch_id`` / ``ingested_at``
"""

from __future__ import annotations

from collections.abc import Sequence

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.bigdata.schema import PATIENT_KEY, raw_columns, raw_string_schema

#: Small-file packing. The corpus is 40,336 files averaging ~6 KB; the Spark
#: default (4 MB open cost, 128 MB partitions) would pack ~32 files per task and
#: create ~1,300 tiny tasks. These values give ~90 tasks of ~450 files each.
SMALL_FILE_CONF = {
    "spark.sql.files.openCostInBytes": str(64 * 1024),
    "spark.sql.files.maxPartitionBytes": str(32 * 1024 * 1024),
}


def read_raw_psv(
    spark: SparkSession,
    source: str | Sequence[str],
    *,
    batch_id: str,
) -> DataFrame:
    """Read raw PSV files into the Bronze shape (all values as strings).

    ``source`` is either a directory, searched recursively for ``*.psv``, or an
    explicit list of files. The header of every file is checked against the
    schema (``enforceSchema=false``), so a file with reordered or renamed
    columns fails loudly instead of being read positionally into wrong columns.
    """
    for key, value in SMALL_FILE_CONF.items():
        spark.conf.set(key, value)

    reader = (
        spark.read.option("header", True)
        .option("sep", "|")
        .option("enforceSchema", False)
        .option("mode", "FAILFAST")
        .schema(raw_string_schema())
    )
    if isinstance(source, str):
        frame = reader.option("recursiveFileLookup", True).option("pathGlobFilter", "*.psv").csv(source)
    else:
        frame = reader.csv(list(source))

    file_path = F.col("_metadata.file_path")
    return frame.select(
        F.regexp_extract(file_path, r"([^/\\]+)\.psv$", 1).alias(PATIENT_KEY),
        *[F.col(column) for column in raw_columns()],
        F.regexp_extract(file_path, r"(training_set[AB])", 1).alias("raw_set"),
        file_path.alias("source_file"),
        F.monotonically_increasing_id().alias("ingest_row_id"),
        F.lit(batch_id).alias("ingest_batch_id"),
        F.current_timestamp().alias("ingested_at"),
    )


def write_bronze(frame: DataFrame, path: str) -> None:
    frame.write.mode("overwrite").partitionBy("raw_set").parquet(path)
