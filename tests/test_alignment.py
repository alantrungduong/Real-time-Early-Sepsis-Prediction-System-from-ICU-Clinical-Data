"""Feature/label alignment regression tests.

These lock in the invariant the Big Data migration depends on: a training example
is identified by ``(patient_id, ICULOS)``, and features stay paired with their
label through that key — never through physical DataFrame row order.

Spark's `repartition`, `groupBy`, `join` and shuffle do not preserve row order,
so any code that silently depends on it would corrupt training there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipelines.processing.feature_builder import (
    AlignmentError,
    add_lookback,
    assert_keys_aligned,
    canonicalize_patient_frame,
    extract_keys,
)
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import FittedPreprocessor

CONFIG = {
    "features": {
        "columns": ["HR"],
        "moving_window_hours": 2,
        "delta_lag_hours": 1,
        "lookback_hours": 3,
        "lookback_padding": -999.0,
    },
    "preprocessing": {"impute_columns": ["HR"]},
}


def _identity_preprocessor(feature_columns: list[str]) -> FittedPreprocessor:
    """A preprocessor that passes values through, so features stay recognisable."""
    return FittedPreprocessor(
        age_gender_values={},
        log_columns=[],
        means={column: 0.0 for column in feature_columns},
        stds={column: 1.0 for column in feature_columns},
        fill_values={column: 0.0 for column in feature_columns},
        feature_columns=list(feature_columns),
    )


def _marker_frame(order: list[tuple[str, int]]) -> pd.DataFrame:
    """Build a frame whose HR uniquely encodes its own (patient, hour) key."""
    return pd.DataFrame(
        [
            {
                "patient_id": patient_id,
                "ICULOS": hour,
                "source": "all",
                "HR": float(int(patient_id[-1]) * 1000 + hour),
                "SepsisLabel": int(patient_id[-1]) * 10 + hour,
            }
            for patient_id, hour in order
        ]
    )


def _expected_hr(patient_id: str, hour: int) -> float:
    return float(int(patient_id[-1]) * 1000 + hour)


def _expected_label(patient_id: str, hour: int) -> float:
    return float(int(patient_id[-1]) * 10 + hour)


# --------------------------------------------------------------------------
# CASE A / B / C — row ordering must not change the result
# --------------------------------------------------------------------------

CONTIGUOUS = [("p1", 1), ("p1", 2), ("p2", 1), ("p2", 2)]
INTERLEAVED = [("p1", 1), ("p2", 1), ("p1", 2), ("p2", 2)]
REVERSED = [("p2", 2), ("p1", 2), ("p2", 1), ("p1", 1)]


@pytest.mark.parametrize(
    ("label", "order"),
    [("contiguous", CONTIGUOUS), ("interleaved", INTERLEAVED), ("reversed", REVERSED)],
)
def test_canonicalization_is_order_independent(label: str, order: list[tuple[str, int]]) -> None:
    canonical = canonicalize_patient_frame(_marker_frame(order))

    assert canonical["patient_id"].tolist() == ["p1", "p1", "p2", "p2"]
    assert canonical["ICULOS"].tolist() == [1, 2, 1, 2]
    assert canonical["HR"].tolist() == [1001.0, 1002.0, 2001.0, 2002.0]


def test_shuffled_rows_produce_the_same_matrix_as_sorted_rows() -> None:
    """CASE C — a random permutation must not change any model input row."""
    rows = [(f"p{patient}", hour) for patient in (1, 2, 3) for hour in range(1, 6)]
    ordered = _marker_frame(rows)

    rng = np.random.default_rng(20260930)
    shuffled = ordered.iloc[rng.permutation(len(ordered))].reset_index(drop=True)
    assert not shuffled.equals(ordered)  # the permutation really did reorder rows

    fitted = _identity_preprocessor(["HR"])
    from_ordered = build_model_matrix(ordered, fitted, CONFIG)
    from_shuffled = build_model_matrix(shuffled, fitted, CONFIG)

    assert from_ordered.feature_names == from_shuffled.feature_names
    np.testing.assert_array_equal(from_ordered.matrix, from_shuffled.matrix)
    assert_keys_aligned(from_ordered.keys, from_shuffled.keys, "shuffled vs ordered")
    np.testing.assert_array_equal(
        from_ordered.labels("SepsisLabel"), from_shuffled.labels("SepsisLabel")
    )


# --------------------------------------------------------------------------
# CASE D — lookback values are the patient's own previous hours
# --------------------------------------------------------------------------


def test_lookback_stacks_the_patients_own_previous_hours() -> None:
    frame = _marker_frame([("p1", h) for h in range(1, 5)] + [("p2", h) for h in range(1, 4)])
    built = build_model_matrix(frame, _identity_preprocessor(["HR"]), CONFIG)

    assert built.feature_names == ["HR__t-0", "HR__t-1", "HR__t-2"]
    padding = CONFIG["features"]["lookback_padding"]
    np.testing.assert_allclose(
        built.matrix,
        np.array(
            [
                [1001, padding, padding],
                [1002, 1001, padding],
                [1003, 1002, 1001],
                [1004, 1003, 1002],
                [2001, padding, padding],
                [2002, 2001, padding],
                [2003, 2002, 2001],
            ],
            dtype=np.float32,
        ),
    )


def test_lookback_never_reaches_into_another_patient() -> None:
    """The first hour of a patient is padded, never filled from the patient before."""
    frame = _marker_frame(INTERLEAVED)
    built = build_model_matrix(frame, _identity_preprocessor(["HR"]), CONFIG)

    padding = CONFIG["features"]["lookback_padding"]
    first_rows = built.keys.index[built.keys["ICULOS"] == 1].tolist()
    for row in first_rows:
        assert built.matrix[row, 1] == padding
        assert built.matrix[row, 2] == padding


# --------------------------------------------------------------------------
# CASE E — the key, the features and the label describe the same source row
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "order"),
    [("contiguous", CONTIGUOUS), ("interleaved", INTERLEAVED), ("reversed", REVERSED)],
)
def test_features_and_labels_stay_paired_by_key(label: str, order: list[tuple[str, int]]) -> None:
    built = build_model_matrix(_marker_frame(order), _identity_preprocessor(["HR"]), CONFIG)
    labels = built.labels("SepsisLabel")

    assert len(built.keys) == len(built.matrix) == len(labels)
    for row in range(len(built.keys)):
        patient_id = built.keys.loc[row, "patient_id"]
        hour = int(built.keys.loc[row, "ICULOS"])
        # t-0 of the lookback is this row's own observation ...
        assert built.matrix[row, 0] == pytest.approx(_expected_hr(patient_id, hour))
        # ... and the label belongs to that same key.
        assert labels[row] == pytest.approx(_expected_label(patient_id, hour))


def test_interleaved_input_is_not_scattered_in_groupby_order() -> None:
    """Reproduces the pre-fix failure mode.

    `add_lookback` used to `vstack` per-patient blocks, returning rows in groupby
    order while callers read labels in frame order. For interleaved input those
    two orders disagree, which silently paired each feature row with the wrong
    label.
    """
    frame = _marker_frame(INTERLEAVED)
    matrix, _ = add_lookback(frame, ["HR"], hours=2, padding=0.0, time_col=None)

    # Rows come back in the caller's row order ...
    np.testing.assert_array_equal(matrix[:, 0], frame["HR"].to_numpy(dtype=np.float32))
    # ... not concatenated per patient, which is what the old implementation did.
    groupby_order = np.array([1001.0, 1002.0, 2001.0, 2002.0], dtype=np.float32)
    assert not np.array_equal(matrix[:, 0], groupby_order)


# --------------------------------------------------------------------------
# CASE F — a violated key invariant must fail loudly
# --------------------------------------------------------------------------


def test_duplicate_patient_hour_is_rejected() -> None:
    frame = _marker_frame([("p1", 1), ("p1", 1), ("p1", 2)])
    with pytest.raises(AlignmentError, match="Duplicate"):
        canonicalize_patient_frame(frame)


def test_duplicate_patient_hour_is_rejected_before_training_prep() -> None:
    frame = _marker_frame([("p1", 1), ("p1", 2), ("p1", 2)])
    with pytest.raises(AlignmentError, match="Duplicate"):
        build_model_matrix(frame, _identity_preprocessor(["HR"]), CONFIG)


def test_missing_key_columns_are_rejected() -> None:
    frame = _marker_frame(CONTIGUOUS).drop(columns=["ICULOS"])
    with pytest.raises(AlignmentError, match="missing canonical key columns"):
        canonicalize_patient_frame(frame)


def test_null_patient_id_is_rejected() -> None:
    frame = _marker_frame(CONTIGUOUS)
    frame.loc[1, "patient_id"] = None
    with pytest.raises(AlignmentError, match="patient_id contains missing values"):
        canonicalize_patient_frame(frame)


def test_non_numeric_iculos_is_rejected() -> None:
    frame = _marker_frame(CONTIGUOUS)
    frame["ICULOS"] = frame["ICULOS"].astype(object)
    frame.loc[2, "ICULOS"] = "not-an-hour"
    with pytest.raises(AlignmentError, match="ICULOS contains non-numeric"):
        canonicalize_patient_frame(frame)


def test_lookback_rejects_out_of_order_hours() -> None:
    frame = _marker_frame([("p1", 2), ("p1", 1)])
    with pytest.raises(AlignmentError, match="must increase strictly"):
        add_lookback(frame, ["HR"], hours=2, padding=0.0)


def test_assert_keys_aligned_detects_mismatches() -> None:
    left = extract_keys(_marker_frame(CONTIGUOUS))
    assert_keys_aligned(left, left.copy(), "identical")

    with pytest.raises(AlignmentError, match="row count mismatch"):
        assert_keys_aligned(left, left.iloc[:2], "short")

    shifted = left.copy()
    shifted.loc[0, "ICULOS"] = 99
    with pytest.raises(AlignmentError, match="ICULOS values differ"):
        assert_keys_aligned(left, shifted, "times")

    renamed = left.copy()
    renamed.loc[0, "patient_id"] = "pX"
    with pytest.raises(AlignmentError, match="patient_id values differ"):
        assert_keys_aligned(left, renamed, "patients")


# --------------------------------------------------------------------------
# Full pipeline configuration, not just the minimal test config
# --------------------------------------------------------------------------


def test_real_config_alignment_survives_shuffling(multi_patient_frame, schema) -> None:
    from src.pipelines.config import load_config
    from src.pipelines.processing.preprocessor import fit_preprocessor

    config = load_config()
    canonical = canonicalize_patient_frame(multi_patient_frame)
    fitted = fit_preprocessor(canonical, config, schema)

    rng = np.random.default_rng(7)
    shuffled = multi_patient_frame.iloc[rng.permutation(len(multi_patient_frame))]

    from_canonical = build_model_matrix(canonical, fitted, config)
    from_shuffled = build_model_matrix(shuffled, fitted, config)

    np.testing.assert_allclose(from_canonical.matrix, from_shuffled.matrix)
    np.testing.assert_array_equal(
        from_canonical.labels(schema["label_column"]),
        from_shuffled.labels(schema["label_column"]),
    )
    assert_keys_aligned(from_canonical.keys, from_shuffled.keys, "real config")


# --------------------------------------------------------------------------
# The property the removed groupby-diff assertion used to check
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_canonicalization_guarantees_strict_monotonicity(seed: int) -> None:
    """Sorting + duplicate rejection imply strictly increasing ICULOS per patient.

    `canonicalize_patient_frame` no longer asserts this explicitly: it holds by
    construction, and the O(n) check it replaced produced a false positive that
    aborted a multi-hour training run. This test is what keeps the property
    honest, across shuffled input and ragged per-patient stay lengths.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for patient in range(40):
        n_hours = int(rng.integers(1, 60))
        for hour in range(1, n_hours + 1):
            rows.append({"patient_id": f"p{patient:06d}", "ICULOS": hour,
                         "source": "A", "HR": float(rng.normal(80, 10))})
    frame = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    canonical = canonicalize_patient_frame(frame)

    increments = canonical.groupby("patient_id", sort=False)["ICULOS"].diff().dropna()
    assert (increments > 0).all(), "ICULOS must strictly increase within each patient"
    assert canonical["patient_id"].is_monotonic_increasing
    assert not canonical.duplicated(["patient_id", "ICULOS"]).any()
    for _, group in canonical.groupby("patient_id", sort=False):
        assert group["ICULOS"].is_monotonic_increasing


def test_non_contiguous_iculos_is_preserved_not_rejected() -> None:
    """Gaps in ICULOS are legitimate; only duplicates and disorder are not."""
    frame = pd.DataFrame(
        {"patient_id": ["p1"] * 4, "ICULOS": [5, 1, 99, 12],
         "source": "A", "HR": [1.0, 2.0, 3.0, 4.0]}
    )
    canonical = canonicalize_patient_frame(frame)
    assert canonical["ICULOS"].tolist() == [1, 5, 12, 99]
    assert canonical["HR"].tolist() == [2.0, 1.0, 4.0, 3.0]
