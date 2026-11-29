"""Column contract for the PhysioNet/CinC 2019 corpus, read from configs/data_schema.json."""

from __future__ import annotations

import json
from functools import lru_cache

from src.shared.paths import PROJECT_ROOT

PATIENT_KEY = "patient_id"
TIME_KEY = "ICULOS"
SOURCE_COLUMN = "source"
SPLIT_COLUMN = "dataset_split"
UNASSIGNED_SPLIT = "unassigned"
SET_B_ID_FLOOR = 100000  # mirrors src.pipelines.processing.silver_pipeline
PATIENT_ID_REGEX = r"^p[0-9]{6}$"


@lru_cache(maxsize=1)
def data_schema() -> dict:
    return json.loads((PROJECT_ROOT / "configs" / "data_schema.json").read_text(encoding="utf-8"))


def clinical_columns() -> list[str]:
    """The 40 clinical columns, in PSV file order (HR ... ICULOS)."""
    return list(data_schema()["clinical_columns"])


def label_column() -> str:
    return data_schema()["label_column"]


def raw_columns() -> list[str]:
    """Every column of a raw PSV file, in file order: 40 clinical + SepsisLabel."""
    return [*clinical_columns(), label_column()]


def lookback_feature_names(feature_columns: list[str], hours: int) -> list[str]:
    """Model feature order, identical to ``feature_builder.add_lookback``: lag-major.

    Lives here (no pyspark import) so serving code can validate a model's
    contract in environments without Spark, e.g. the Airflow worker.
    """
    return [f"{column}__t-{lag}" for lag in range(hours) for column in feature_columns]


def raw_string_schema():
    """All-string schema for Bronze: values are stored exactly as written in the file."""
    from pyspark.sql.types import StringType, StructField, StructType

    return StructType([StructField(column, StringType(), True) for column in raw_columns()])
