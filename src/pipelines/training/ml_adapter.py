from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.pipelines.processing.feature_builder import canonicalize_patient_frame
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import fit_preprocessor


def prepare_fold(
    train_patients: pd.DataFrame,
    valid_patients: pd.DataFrame,
    config: dict[str, Any],
    schema: dict[str, Any],
    frozen_log_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Build the train/validation matrices for one CV fold.

    Both frames are canonicalized before anything else, and features and labels
    are then taken from the same canonical frame, so ``X`` and ``y`` stay paired
    by ``(patient_id, ICULOS)`` rather than by incoming row order.
    """

    train_canonical = canonicalize_patient_frame(train_patients)
    valid_canonical = canonicalize_patient_frame(valid_patients)

    fitted = fit_preprocessor(train_canonical, config, schema, frozen_log_columns=frozen_log_columns)
    train_built = build_model_matrix(train_canonical, fitted, config)
    valid_built = build_model_matrix(valid_canonical, fitted, config)

    if train_built.feature_names != valid_built.feature_names:
        raise ValueError("Train and validation feature schemas differ")

    label = schema["label_column"]
    return {
        "X_train": train_built.matrix,
        "y_train": train_built.labels(label),
        "X_valid": valid_built.matrix,
        "y_valid": valid_built.labels(label),
        "train_keys": train_built.keys,
        "valid_keys": valid_built.keys,
        "valid_groups": valid_built.groups(),
        "valid_sources": valid_built.frame["source"].astype(str).to_numpy(),
        "preprocessor": fitted,
        "feature_columns": train_built.feature_names,
    }


def group_patient_outputs(
    groups: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    label_groups: list[np.ndarray] = []
    probability_groups: list[np.ndarray] = []
    for patient_id in dict.fromkeys(groups.tolist()):
        mask = groups == patient_id
        label_groups.append(labels[mask])
        probability_groups.append(probabilities[mask])
    return label_groups, probability_groups
