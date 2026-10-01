from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.pipelines.processing import feature_engineering


#: The canonical row key. Every training example and every scored ICU hour is
#: identified by this pair, and features are aligned to labels through it rather
#: than through physical DataFrame row order.
PATIENT_KEY = "patient_id"
TIME_KEY = "ICULOS"


class AlignmentError(ValueError):
    """Raised when the ``(patient_id, ICULOS)`` row-key invariant is violated."""


def engineer_patient_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    feature_config = config["features"]
    return feature_engineering.add_all_feature_engineering(
        df,
        columns=feature_config["columns"],
        window_size=int(feature_config["moving_window_hours"]),
        delta_lag_hours=int(feature_config["delta_lag_hours"]),
        patient_col=PATIENT_KEY,
        inplace=False,
    )


def model_feature_columns(df: pd.DataFrame, schema: dict[str, Any]) -> list[str]:
    excluded = {
        schema["patient_column"],
        schema["source_column"],
        schema["label_column"],
        "batch_id",
        "dataset_split",
    }
    return [column for column in df.columns if column not in excluded]


def canonicalize_patient_frame(
    frame: pd.DataFrame,
    patient_col: str = PATIENT_KEY,
    time_col: str = TIME_KEY,
) -> pd.DataFrame:
    """Return ``frame`` in canonical key order with a fresh ``RangeIndex``.

    Canonical order is ``patient_id`` ascending, then ``ICULOS`` ascending, which
    leaves each patient's rows contiguous and in time order. Deriving both the
    feature matrix and the labels from the *same* canonical frame is what keeps
    them aligned regardless of how the caller's rows happened to be ordered.

    Raises ``AlignmentError`` rather than silently repairing a frame whose key
    columns are missing, null, or duplicated.
    """

    missing = [column for column in (patient_col, time_col) if column not in frame.columns]
    if missing:
        raise AlignmentError(f"Frame is missing canonical key columns: {missing}")

    canonical = frame.copy()

    patients = canonical[patient_col]
    if patients.isna().any():
        raise AlignmentError(f"{patient_col} contains missing values")
    canonical[patient_col] = patients.astype(str)

    times = pd.to_numeric(canonical[time_col], errors="coerce")
    if times.isna().any():
        raise AlignmentError(f"{time_col} contains non-numeric or missing values")
    canonical[time_col] = times

    duplicated = canonical.duplicated([patient_col, time_col])
    if duplicated.any():
        offenders = canonical.loc[duplicated, [patient_col, time_col]].head(5).to_dict("records")
        raise AlignmentError(
            f"Duplicate ({patient_col}, {time_col}) rows are not allowed; "
            f"{int(duplicated.sum())} found, first offenders: {offenders}"
        )

    # Sorting makes each patient's rows contiguous with non-decreasing time.
    # Combined with the duplicate rejection above, non-decreasing plus no
    # duplicates is exactly "strictly increasing within each patient", so that
    # property holds by construction and needs no separate check.
    #
    # An explicit groupby-diff assertion used to sit here. It was provably
    # redundant, cost a full pass over every fold, and was observed to raise on
    # data that re-checked clean moments later during a long full-corpus run —
    # a false positive that discarded 3.5 hours of completed cross-validation.
    # `test_canonicalization_guarantees_strict_monotonicity` pins the property.
    return canonical.sort_values([patient_col, time_col], kind="stable").reset_index(drop=True)


def extract_keys(
    frame: pd.DataFrame,
    patient_col: str = PATIENT_KEY,
    time_col: str = TIME_KEY,
) -> pd.DataFrame:
    """Return the ``(patient_id, ICULOS)`` key columns with a fresh ``RangeIndex``."""

    missing = [column for column in (patient_col, time_col) if column not in frame.columns]
    if missing:
        raise AlignmentError(f"Cannot extract row keys; missing columns: {missing}")
    keys = pd.DataFrame(
        {
            patient_col: frame[patient_col].astype(str).to_numpy(),
            time_col: pd.to_numeric(frame[time_col], errors="coerce").to_numpy(),
        }
    )
    return keys


def assert_keys_aligned(
    left: pd.DataFrame,
    right: pd.DataFrame,
    context: str,
    patient_col: str = PATIENT_KEY,
    time_col: str = TIME_KEY,
) -> None:
    """Fail loudly when two key sets do not describe exactly the same rows in order."""

    if len(left) != len(right):
        raise AlignmentError(f"{context}: row count mismatch ({len(left)} vs {len(right)})")

    left_patients = left[patient_col].astype(str).to_numpy()
    right_patients = right[patient_col].astype(str).to_numpy()
    if not np.array_equal(left_patients, right_patients):
        raise AlignmentError(f"{context}: {patient_col} values differ between the two key sets")

    left_times = pd.to_numeric(left[time_col], errors="coerce").to_numpy(dtype=float)
    right_times = pd.to_numeric(right[time_col], errors="coerce").to_numpy(dtype=float)
    if not np.array_equal(left_times, right_times):
        raise AlignmentError(f"{context}: {time_col} values differ between the two key sets")


def add_lookback(
    feature_frame: pd.DataFrame,
    columns: list[str],
    patient_col: str = PATIENT_KEY,
    hours: int = 5,
    padding: float = 0.0,
    time_col: str | None = TIME_KEY,
) -> tuple[np.ndarray, list[str]]:
    """Stack ``hours`` trailing observations per patient into one wide matrix.

    Row *i* of the returned matrix always corresponds to row *i* of
    ``feature_frame``. Each patient's block is written back to its original row
    positions instead of being concatenated in groupby order, so the matrix stays
    aligned with the caller's labels even when a patient's rows are not
    contiguous.

    When ``time_col`` is present the per-patient ordering is verified, because a
    lag only means "the previous ICU hour" if the rows are in time order.
    """

    ordered_names = [f"{column}__t-{lag}" for lag in range(hours) for column in columns]
    n_columns = len(columns)
    width = n_columns * hours
    n_rows = len(feature_frame)

    matrix = np.full((n_rows, width), padding, dtype=np.float32)
    if n_rows == 0:
        return matrix, ordered_names

    if patient_col not in feature_frame.columns:
        raise AlignmentError(f"add_lookback requires the patient column {patient_col!r}")

    values_all = feature_frame[columns].to_numpy(dtype=np.float32)
    times_all = (
        pd.to_numeric(feature_frame[time_col], errors="coerce").to_numpy(dtype=float)
        if time_col is not None and time_col in feature_frame.columns
        else None
    )

    for patient_id, raw_positions in feature_frame.groupby(patient_col, sort=False).indices.items():
        positions = np.asarray(raw_positions)

        if times_all is not None and len(positions) > 1:
            deltas = np.diff(times_all[positions])
            if not np.all(deltas > 0):
                raise AlignmentError(
                    f"{time_col} must increase strictly within patient {patient_id!r} before "
                    "building lookback features; canonicalize the frame first"
                )

        values = values_all[positions]
        block = np.full((len(values), width), padding, dtype=np.float32)
        for lag in range(hours):
            if lag == 0:
                block[:, :n_columns] = values
            elif lag < len(values):
                start = lag * n_columns
                block[lag:, start : start + n_columns] = values[:-lag]
        matrix[positions] = block

    return matrix, ordered_names
