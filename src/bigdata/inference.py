"""Distributed scoring of Gold feature rows with a frozen, already-trained model.

This is **inference only**. Nothing here fits, tunes, re-thresholds or promotes
a model. The booster bytes are broadcast to the executors, so scoring works
the same on a local session and on a standalone cluster with no shared disk.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession

from src.bigdata.features import lookback_feature_names
from src.pipelines.processing.preprocessor import FittedPreprocessor

PREDICTION_SCHEMA = (
    "patient_id string, ICULOS int, source string, dataset_split string, "
    "SepsisLabel int, risk_score float, prediction int, model_version string"
)


@dataclass(frozen=True)
class FrozenModel:
    name: str
    model_dir: Path
    model_bytes: bytes
    model_sha256: str
    threshold: float
    feature_names: list[str]
    fitted: FittedPreprocessor
    config: dict[str, Any]


def load_frozen_model(model_dir: str | Path) -> FrozenModel:
    """Load a registered model directory and check its feature contract."""
    root = Path(model_dir)
    if not (root / "model.json").is_file():
        raise FileNotFoundError(f"No model.json under {root}")
    read = lambda name: json.loads((root / name).read_text(encoding="utf-8"))  # noqa: E731
    fitted = FittedPreprocessor.from_dict(read("preprocessor.json"))
    config = read("feature_config.json")
    if "features" not in config:
        config = {"features": config, "preprocessing": {"impute_columns": ["HR", "O2Sat", "Temp"]}}
    names = read("feature_schema.json")["columns"]
    expected = lookback_feature_names(fitted.feature_columns, int(config["features"]["lookback_hours"]))
    if names != expected:
        raise ValueError(
            "Model feature schema does not match the lookback order the Spark port produces; "
            "refusing to score with a mismatched contract"
        )
    model_bytes = (root / "model.json").read_bytes()
    return FrozenModel(
        name=root.name,
        model_dir=root,
        model_bytes=model_bytes,
        model_sha256=hashlib.sha256(model_bytes).hexdigest(),
        threshold=float(read("threshold.json")["threshold"]),
        feature_names=names,
        fitted=fitted,
        config=config,
    )


def score_features(spark: SparkSession, frame: DataFrame, model: FrozenModel) -> DataFrame:
    """Append ``risk_score`` (float32) and ``prediction`` to Gold feature rows.

    The probability and the threshold comparison are computed exactly as the
    Pandas evaluator does - sigmoid over XGBoost margins, then ``>=`` on the
    float32 array - so a row sitting exactly on the threshold is classified the
    same way in both implementations.
    """
    model_bytes = spark.sparkContext.broadcast(model.model_bytes)
    names = list(model.feature_names)
    threshold = float(model.threshold)
    version = model.name

    def _score(batches):
        import numpy as np
        import pandas as pd
        import xgboost as xgb

        from src.shared.math import sigmoid

        booster = xgb.Booster()
        booster.load_model(bytearray(model_bytes.value))
        # One thread per task: Spark already runs one task per core.
        booster.set_param({"nthread": 1})
        for batch in batches:
            if batch.empty:
                continue
            matrix = np.stack(batch["features"].to_numpy()).astype(np.float32, copy=False)
            margins = booster.predict(xgb.DMatrix(matrix, feature_names=names), output_margin=True)
            probabilities = sigmoid(margins)
            yield pd.DataFrame(
                {
                    "patient_id": batch["patient_id"].astype(str),
                    "ICULOS": batch["ICULOS"].astype("int32"),
                    "source": batch["source"].astype(str),
                    "dataset_split": batch["dataset_split"].astype(str),
                    "SepsisLabel": batch["SepsisLabel"].astype("int32"),
                    "risk_score": probabilities.astype(np.float32),
                    "prediction": (probabilities >= threshold).astype(np.int32),
                    "model_version": version,
                }
            )

    return frame.mapInPandas(_score, PREDICTION_SCHEMA)


def evaluate_predictions(predictions, threshold: float) -> dict[str, Any]:
    """Full + per-hospital metrics with the frozen metric code, on a Pandas frame.

    Rows are put in canonical ``(patient_id, ICULOS)`` order first: the utility
    score is computed per patient over time, so time order is part of the metric.
    """
    import numpy as np

    from src.pipelines.training.evaluator import cohort_metrics

    ordered = predictions.sort_values(["patient_id", "ICULOS"], kind="stable").reset_index(drop=True)
    return cohort_metrics(
        ordered["SepsisLabel"].to_numpy(dtype=int),
        ordered["risk_score"].to_numpy(dtype=np.float32),
        ordered["patient_id"].astype(str).to_numpy(),
        ordered["source"].astype(str).to_numpy(),
        threshold,
    )
