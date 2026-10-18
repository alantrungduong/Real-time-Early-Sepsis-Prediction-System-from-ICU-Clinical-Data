"""Pandas <-> PySpark parity, measured one transformation family at a time.

The frozen Pandas pipeline is the specification. For a given set of raw patient
files this module runs both implementations and reports, per family, how far
the Spark result is from the Pandas one:

    silver -> imputed vitals -> moving -> delta -> scores -> expanding -> mask
           -> standardized (83) -> lookback matrix (415, float32) -> probabilities

Every comparison is keyed by ``(patient_id, ICULOS)``; both sides are put in
canonical order before any value is compared, and the keys themselves are
checked to be identical first, so a row-alignment bug cannot hide behind a
small numeric tolerance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.bigdata import bronze, features, inference, silver
from src.bigdata.schema import PATIENT_KEY, TIME_KEY, clinical_columns, label_column


def family_columns(config: dict[str, Any]) -> dict[str, list[str]]:
    """Engineered columns grouped by the Pandas function that creates them."""
    cfg = config["features"]
    columns = list(cfg["columns"])
    window = int(cfg["moving_window_hours"])
    lag = int(cfg["delta_lag_hours"])
    return {
        "imputed_vitals": list(config["preprocessing"]["impute_columns"]),
        "moving": [f"{c}_moving_{kind}_w{window}" for c in columns for kind in ("mean", "var", "slope")],
        "delta": [f"{c}_delta_lag{lag}h" for c in columns],
        "scores": ["partial_qSOFA", "NEWS_resp", "NEWS_o2sat", "NEWS_sbp", "NEWS_hr", "NEWS_temp", "NEWS"],
        "expanding": [f"{c}_expanding_{kind}" for c in columns for kind in ("mean", "min", "max")],
        "etco2_mask": ["EtCO2_mask"],
    }


def compare_columns(reference: pd.DataFrame, candidate: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Null-mask agreement plus max absolute / relative difference over ``columns``."""
    worst_abs = worst_rel = 0.0
    null_mismatches = 0
    per_column: dict[str, dict[str, float]] = {}
    for column in columns:
        ref = pd.to_numeric(reference[column], errors="coerce").to_numpy(dtype=float)
        got = pd.to_numeric(candidate[column], errors="coerce").to_numpy(dtype=float)
        ref_na, got_na = np.isnan(ref), np.isnan(got)
        mismatched = int((ref_na != got_na).sum())
        both = ~ref_na & ~got_na
        diff = np.abs(ref[both] - got[both])
        abs_max = float(diff.max()) if diff.size else 0.0
        rel_max = float((diff / np.maximum(1.0, np.abs(ref[both]))).max()) if diff.size else 0.0
        per_column[column] = {"null_mismatches": mismatched, "max_abs_diff": abs_max, "max_rel_diff": rel_max}
        null_mismatches += mismatched
        worst_abs, worst_rel = max(worst_abs, abs_max), max(worst_rel, rel_max)
    return {
        "n_columns": len(columns),
        "null_mismatches": null_mismatches,
        "max_abs_diff": worst_abs,
        "max_rel_diff": worst_rel,
        "worst_columns": sorted(per_column, key=lambda c: per_column[c]["max_rel_diff"], reverse=True)[:3],
    }


def _keys_identical(reference: pd.DataFrame, candidate: pd.DataFrame) -> bool:
    if len(reference) != len(candidate):
        return False
    same_patients = np.array_equal(
        reference[PATIENT_KEY].astype(str).to_numpy(), candidate[PATIENT_KEY].astype(str).to_numpy()
    )
    same_times = np.array_equal(
        reference[TIME_KEY].to_numpy(dtype=float), candidate[TIME_KEY].to_numpy(dtype=float)
    )
    return bool(same_patients and same_times)


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values([PATIENT_KEY, TIME_KEY], kind="stable").reset_index(drop=True)


def pandas_reference(paths: list[Path], model: inference.FrozenModel) -> dict[str, Any]:
    """Run the frozen Pandas pipeline exactly as run_reference_baseline.py does."""
    import xgboost as xgb

    from src.pipelines.processing import cleaning
    from src.pipelines.processing.feature_builder import (
        canonicalize_patient_frame,
        engineer_patient_features,
    )
    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.pipelines.processing.preprocessor import transform_patients
    from src.pipelines.processing.silver_pipeline import _read_patient
    from src.shared.math import sigmoid
    from src.bigdata.schema import data_schema

    schema = data_schema()
    canonical = canonicalize_patient_frame(
        pd.concat([_read_patient(path, schema) for path in paths], ignore_index=True)
    )
    imputed = cleaning.forward_fill_impute(
        canonical,
        columns=list(model.config["preprocessing"]["impute_columns"]),
        patient_col=PATIENT_KEY,
        fitted_age_gender_values=model.fitted.age_gender_values,
        inplace=False,
    )
    engineered = engineer_patient_features(imputed, model.config)
    transformed = transform_patients(canonical, model.fitted, model.config)
    built = build_model_matrix(canonical, model.fitted, model.config)

    booster = xgb.Booster()
    booster.load_model(bytearray(model.model_bytes))
    margins = booster.predict(xgb.DMatrix(built.matrix, feature_names=built.feature_names), output_margin=True)
    probabilities = sigmoid(margins)
    return {
        "canonical": canonical,
        "engineered": engineered,
        "transformed": transformed,
        "matrix": built.matrix,
        "feature_names": built.feature_names,
        "probabilities": probabilities,
        "predictions": (probabilities >= model.threshold).astype(int),
    }


def spark_candidate(spark, paths: list[Path], model: inference.FrozenModel) -> dict[str, Any]:
    """Run the Spark port over the same files and bring each stage back to Pandas."""
    raw = bronze.read_raw_psv(spark, [path.resolve().as_posix() for path in paths], batch_id="parity")
    typed = silver.bronze_to_silver(raw)
    quality = silver.validate_silver(typed, strict=True)
    base = typed.drop("ingest_row_id").cache()

    keys = [PATIENT_KEY, TIME_KEY]
    impute_columns = list(model.config["preprocessing"]["impute_columns"])
    imputed = features.impute_vitals(base, model.fitted, impute_columns)
    engineered = features.engineer_features(imputed, model.config)
    transformed = features.transform_features(base, model.fitted, model.config)
    gold = features.build_feature_frame(
        base, model.fitted, model.config,
        keep=[PATIENT_KEY, features.F.col(TIME_KEY).cast("int").alias(TIME_KEY), "source",
              "dataset_split", label_column()],
    ).cache()
    scored = inference.score_features(spark, gold, model)

    engineered_columns = [c for family in family_columns(model.config).values() for c in family]
    z_columns = [f"{features.Z_PREFIX}{name}" for name in model.fitted.feature_columns]
    result = {
        "quality": quality,
        "silver": _canonical(base.select(*keys, *clinical_columns()[:-1], label_column(), "source").toPandas()),
        "engineered": _canonical(engineered.select(*keys, *engineered_columns).toPandas()),
        "transformed": _canonical(transformed.select(*keys, *z_columns).toPandas()),
        "gold": _canonical(gold.select(PATIENT_KEY, TIME_KEY, "features").toPandas()),
        "scored": _canonical(scored.toPandas()),
    }
    gold.unpersist()
    base.unpersist()
    return result


def run_parity(spark, paths: list[Path], model: inference.FrozenModel) -> dict[str, Any]:
    """Full family-by-family parity report for ``paths``."""
    ref = pandas_reference(paths, model)
    got = spark_candidate(spark, paths, model)
    canonical = ref["canonical"]
    report: dict[str, Any] = {
        "n_patients": int(canonical[PATIENT_KEY].nunique()),
        "n_rows": int(len(canonical)),
        "silver_quality": got["quality"],
        "families": {},
    }

    # 0. Row keys must be identical before any value comparison means anything.
    report["keys_identical"] = {
        stage: _keys_identical(canonical, got[stage])
        for stage in ("silver", "engineered", "transformed", "gold", "scored")
    }

    silver_columns = [*clinical_columns()[:-1], label_column()]
    report["families"]["silver_values"] = compare_columns(canonical, got["silver"], silver_columns)
    report["source_identical"] = bool(
        np.array_equal(canonical["source"].astype(str).to_numpy(), got["silver"]["source"].astype(str).to_numpy())
    )

    for family, columns in family_columns(model.config).items():
        report["families"][family] = compare_columns(ref["engineered"], got["engineered"], columns)

    transformed_ref = ref["transformed"].reset_index(drop=True)
    # ICULOS is both a key and a model feature: drop the keys before renaming
    # z__ICULOS back, or the two ICULOS columns collide.
    transformed_got = got["transformed"].drop(columns=[PATIENT_KEY, TIME_KEY]).rename(
        columns={f"{features.Z_PREFIX}{name}": name for name in model.fitted.feature_columns}
    )
    report["families"]["standardized_83"] = compare_columns(
        transformed_ref, transformed_got, list(model.fitted.feature_columns)
    )

    matrix_ref = ref["matrix"]
    matrix_got = np.stack(got["gold"]["features"].to_numpy()).astype(np.float32)
    differing = matrix_ref != matrix_got
    report["lookback_matrix"] = {
        "shape_reference": list(matrix_ref.shape),
        "shape_spark": list(matrix_got.shape),
        "feature_names_identical": ref["feature_names"] == model.feature_names,
        "cells": int(matrix_ref.size),
        "cells_bitwise_different": int(differing.sum()),
        "fraction_bitwise_different": float(differing.mean()) if differing.size else 0.0,
        "max_abs_diff": float(np.abs(matrix_ref - matrix_got).max()) if matrix_ref.size else 0.0,
    }

    prob_ref = np.asarray(ref["probabilities"], dtype=np.float32)
    prob_got = got["scored"]["risk_score"].to_numpy(dtype=np.float32)
    report["predictions"] = {
        "rows": int(len(prob_ref)),
        "probabilities_bitwise_different": int((prob_ref != prob_got).sum()),
        "max_abs_probability_diff": float(np.abs(prob_ref - prob_got).max()) if len(prob_ref) else 0.0,
        "threshold": model.threshold,
        "label_disagreements": int((ref["predictions"] != got["scored"]["prediction"].to_numpy()).sum()),
    }
    return report
