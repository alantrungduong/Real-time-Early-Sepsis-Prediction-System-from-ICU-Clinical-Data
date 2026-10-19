"""Model matrix for ONE patient's history, for the streaming path.

``build_model_matrix`` is written for many patients at once; on one patient
it costs a median 146 ms per call, almost all of it groupby/transform
machinery, against a median 86 ms for this path
(reports/bigdata/evidence_builder.json). Streaming re-scores one patient per
state update, so that overhead matters. This builds the identical matrix through the *same* Pandas
primitives, called on their documented single-patient path
(``patient_col=None``):

* ``cleaning.forward_fill_impute`` without a patient column,
* ``feature_engineering.add_all_feature_engineering`` without a patient column,
  i.e. plain ``Series.rolling`` / ``expanding`` / ``diff``,
* the same signed-log -> fitted fill -> z-score -> float32 -> lookback sequence.

Pandas' rolling kernels restart their accumulators at every group boundary, so
the single-series result is the grouped result. That is an argument, not a
proof; ``tests/test_streaming.py`` checks it against ``build_model_matrix``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.pipelines.processing import cleaning, feature_engineering
from src.pipelines.processing.preprocessor import FittedPreprocessor


def patient_feature_matrix(
    history: pd.DataFrame,
    fitted: FittedPreprocessor,
    config: dict[str, Any],
) -> np.ndarray:
    """Return the ``len(history) x 415`` float32 matrix for one patient.

    ``history`` must hold one patient's rows, sorted by ICULOS, with unique
    ICULOS values, and the raw clinical columns with NaN for missing.
    """
    if history.empty:
        return np.zeros((0, len(fitted.feature_columns) * int(config["features"]["lookback_hours"])), np.float32)
    feature_config = config["features"]
    imputed = cleaning.forward_fill_impute(
        history,
        columns=list(config["preprocessing"]["impute_columns"]),
        patient_col=None,
        fitted_age_gender_values=fitted.age_gender_values,
        inplace=False,
    )
    featured = feature_engineering.add_all_feature_engineering(
        imputed,
        columns=feature_config["columns"],
        window_size=int(feature_config["moving_window_hours"]),
        delta_lag_hours=int(feature_config["delta_lag_hours"]),
        patient_col=None,
        inplace=False,
    )

    log_columns = set(fitted.log_columns)
    columns = []
    for name in fitted.feature_columns:
        values = pd.to_numeric(featured[name], errors="coerce")
        if name in log_columns:
            values = np.sign(values) * np.log1p(np.abs(values))
        values = values.fillna(fitted.fill_values[name])
        columns.append(((values - fitted.means[name]) / fitted.stds[name]).to_numpy(dtype=np.float32))
    current = np.column_stack(columns)

    hours = int(feature_config["lookback_hours"])
    padding = float(feature_config["lookback_padding"])
    n_rows, n_columns = current.shape
    matrix = np.full((n_rows, n_columns * hours), padding, dtype=np.float32)
    for lag in range(hours):
        if lag == 0:
            matrix[:, :n_columns] = current
        elif lag < n_rows:
            matrix[lag:, lag * n_columns:(lag + 1) * n_columns] = current[:-lag]
    return matrix
