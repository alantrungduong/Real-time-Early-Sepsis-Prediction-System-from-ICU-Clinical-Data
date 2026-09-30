"""The single place where a patient frame becomes the model's input matrix.

Training, evaluation and inference all go through :func:`build_model_matrix`, so
the three paths cannot drift apart in preprocessing, feature engineering, column
ordering or lookback configuration. The returned :class:`ModelMatrix` carries the
``(patient_id, ICULOS)`` key of every row, which is how labels are attached —
never by relying on physical row order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.pipelines.processing.feature_builder import (
    PATIENT_KEY,
    TIME_KEY,
    AlignmentError,
    add_lookback,
    canonicalize_patient_frame,
    extract_keys,
)
from src.pipelines.processing.preprocessor import FittedPreprocessor, transform_patients


@dataclass(frozen=True)
class ModelMatrix:
    """A model input matrix together with the row keys it was built from.

    ``frame`` is the *canonical* frame, not the transformed one. ``ICULOS`` is
    both the row key and a model feature, so the transformed frame holds a
    standardized ``ICULOS`` that is no longer a usable key — keys and labels are
    therefore always read from the pre-transform frame.
    """

    matrix: np.ndarray
    feature_names: list[str]
    keys: pd.DataFrame
    frame: pd.DataFrame

    def labels(self, label_column: str) -> np.ndarray:
        """Return labels taken from the same canonical frame as the features."""
        if label_column not in self.frame.columns:
            raise AlignmentError(f"Frame has no label column {label_column!r}")
        labels = self.frame[label_column].to_numpy(dtype="float32")
        if len(labels) != len(self.matrix):
            raise AlignmentError(
                f"Label count {len(labels)} does not match feature rows {len(self.matrix)}"
            )
        return labels

    def groups(self) -> np.ndarray:
        """Return the patient id of every row, for patient-grouped splitting."""
        return self.keys[PATIENT_KEY].astype(str).to_numpy()


def build_model_matrix(
    frame: pd.DataFrame,
    fitted: FittedPreprocessor,
    config: dict[str, Any],
) -> ModelMatrix:
    """Canonicalize, preprocess and expand ``frame`` into the model input matrix.

    The frame is canonicalized first, so the caller may pass rows in any order:
    what comes back is always keyed by ``(patient_id, ICULOS)`` ascending.
    """

    canonical = canonicalize_patient_frame(frame)
    canonical_keys = extract_keys(canonical)

    transformed = transform_patients(canonical, fitted, config)
    # Preprocessing is index-aligned throughout, so an unchanged index proves no
    # row was reordered, added or dropped. The key columns themselves cannot be
    # compared here because ICULOS is also a standardized model feature.
    if not transformed.index.equals(canonical.index):
        raise AlignmentError(
            "Preprocessing changed the row index of the canonical frame; "
            "features and labels can no longer be aligned by position"
        )

    feature_config = config["features"]
    # ICULOS is standardized in `transformed`, so lookback ordering is verified
    # against the canonical frame instead of re-deriving it from feature values.
    matrix, feature_names = add_lookback(
        transformed,
        fitted.feature_columns,
        hours=int(feature_config["lookback_hours"]),
        padding=float(feature_config["lookback_padding"]),
        time_col=None,
    )

    if len(matrix) != len(canonical_keys):
        raise AlignmentError(
            f"Lookback produced {len(matrix)} rows for {len(canonical_keys)} row keys"
        )

    return ModelMatrix(
        matrix=matrix,
        feature_names=feature_names,
        keys=canonical_keys,
        frame=canonical,
    )


__all__ = ["ModelMatrix", "build_model_matrix", "PATIENT_KEY", "TIME_KEY"]
