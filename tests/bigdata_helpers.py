"""Shared helpers for the PySpark / streaming tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.bigdata import inference
from src.shared.paths import PROJECT_ROOT

FROZEN_MODEL = PROJECT_ROOT / "artifacts" / "models" / "reference_baseline_v1"


def model_for_tests(paths: list[Path], directory: Path) -> inference.FrozenModel:
    """The frozen reference model when present, else a test-only stand-in."""
    if (FROZEN_MODEL / "model.json").is_file():
        return inference.load_frozen_model(FROZEN_MODEL)
    return _test_only_model(paths, directory)


def _test_only_model(paths: list[Path], directory: Path) -> inference.FrozenModel:
    """Fresh-clone fallback: preprocessor fitted on the sample, toy 2-round booster.

    Exercises exactly the same code paths as the frozen model; it is never
    saved anywhere and has no meaning beyond this test.
    """
    import hashlib
    import json

    import xgboost as xgb

    from src.pipelines.processing.feature_builder import canonicalize_patient_frame
    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.pipelines.processing.preprocessor import fit_preprocessor
    from src.pipelines.processing.silver_pipeline import _read_patient
    from src.bigdata.schema import data_schema

    config = json.loads((PROJECT_ROOT / "artifacts" / "models" / "v1" / "feature_config.json").read_text())
    config = {
        "features": {"columns": ["HR", "O2Sat", "Temp", "SBP", "Resp"], "moving_window_hours": 6,
                     "delta_lag_hours": 1, "lookback_hours": 5, "lookback_padding": 0.0},
        "preprocessing": {"impute_columns": ["HR", "O2Sat", "Temp"], "skew_threshold": 1.0},
    } if "features" not in config or "columns" not in config.get("features", {}) else config
    frame = canonicalize_patient_frame(
        pd.concat([_read_patient(path, data_schema()) for path in paths], ignore_index=True)
    )
    fitted = fit_preprocessor(frame, config, data_schema())
    built = build_model_matrix(frame, fitted, config)
    labels = frame["SepsisLabel"].to_numpy(dtype=float)
    booster = xgb.train(
        {"max_depth": 2, "eta": 0.3, "objective": "binary:logistic"},
        xgb.DMatrix(built.matrix, label=labels, feature_names=built.feature_names),
        num_boost_round=2,
    )
    raw = bytes(booster.save_raw("json"))
    return inference.FrozenModel(
        name="test-only", model_dir=directory, model_bytes=raw,
        model_sha256=hashlib.sha256(raw).hexdigest(), threshold=0.45,
        feature_names=built.feature_names, fitted=fitted, config=config,
    )
