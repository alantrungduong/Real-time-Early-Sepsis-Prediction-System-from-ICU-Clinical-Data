"""Causality tests: a feature for ICU hour t must never use data from t+1 onward.

This is the invariant that makes the batch pipeline replayable as a stream. The
core pattern below is "truncate, extend with extreme values, recompute, compare":
if appending future hours changes any earlier row, the feature looks ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipelines.config import load_config
from src.pipelines.processing import cleaning, feature_engineering
from src.pipelines.processing.feature_builder import add_lookback, canonicalize_patient_frame
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import fit_preprocessor

VITALS = ["HR", "O2Sat", "Temp", "SBP", "Resp"]

#: A value no plausible physiology would produce, so any leak is unmistakable.
EXTREME = 9_999.0


def _history(n_hours: int, patient_id: str = "p000001") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": patient_id,
            "ICULOS": range(1, n_hours + 1),
            "HR": [70.0 + hour for hour in range(n_hours)],
            "O2Sat": [96.0 + (hour % 3) for hour in range(n_hours)],
            "Temp": [36.6 + (hour % 4) * 0.2 for hour in range(n_hours)],
            "SBP": [115.0 + hour for hour in range(n_hours)],
            "Resp": [17.0 + (hour % 5) for hour in range(n_hours)],
            "EtCO2": [np.nan] * n_hours,
        }
    )


def _extend_with_extremes(frame: pd.DataFrame, n_future: int = 2) -> pd.DataFrame:
    """Append future hours whose vitals are absurd, to expose any look-ahead."""
    last_hour = int(frame["ICULOS"].max())
    future = pd.DataFrame(
        {
            "patient_id": frame["patient_id"].iloc[0],
            "ICULOS": range(last_hour + 1, last_hour + 1 + n_future),
            **{column: [EXTREME] * n_future for column in VITALS},
            "EtCO2": [EXTREME] * n_future,
        }
    )
    return pd.concat([frame, future], ignore_index=True)


def _engineered(frame: pd.DataFrame) -> pd.DataFrame:
    return feature_engineering.add_all_feature_engineering(
        frame,
        columns=VITALS,
        window_size=6,
        delta_lag_hours=1,
        patient_col="patient_id",
    )


# --------------------------------------------------------------------------
# Whole feature set
# --------------------------------------------------------------------------


def test_appending_future_hours_does_not_change_earlier_features() -> None:
    present = _engineered(_history(10))
    extended = _engineered(_extend_with_extremes(_history(10)))

    pd.testing.assert_frame_equal(extended.iloc[:10], present, check_dtype=False)


@pytest.mark.parametrize(
    "column_suffix",
    [
        "_moving_mean_w6",
        "_moving_var_w6",
        "_moving_slope_w6",
        "_delta_lag1h",
        "_expanding_mean",
        "_expanding_min",
        "_expanding_max",
    ],
)
def test_each_feature_family_is_trailing_only(column_suffix: str) -> None:
    present = _engineered(_history(10))
    extended = _engineered(_extend_with_extremes(_history(10)))

    for vital in VITALS:
        column = f"{vital}{column_suffix}"
        np.testing.assert_allclose(
            extended[column].to_numpy()[:10],
            present[column].to_numpy(),
            err_msg=f"{column} changed when future hours were appended",
        )


def test_rowwise_clinical_scores_are_unaffected_by_future_hours() -> None:
    present = _engineered(_history(10))
    extended = _engineered(_extend_with_extremes(_history(10)))

    for column in ["partial_qSOFA", "NEWS", "NEWS_hr", "NEWS_resp", "EtCO2_mask"]:
        np.testing.assert_array_equal(
            extended[column].to_numpy()[:10], present[column].to_numpy()
        )


# --------------------------------------------------------------------------
# Individual mechanisms
# --------------------------------------------------------------------------


def test_rolling_window_only_looks_back() -> None:
    frame = pd.DataFrame(
        {"patient_id": "p1", "ICULOS": [1, 2, 3, 4], "HR": [10.0, 20.0, 30.0, 40.0]}
    )
    result = feature_engineering.add_moving_features(
        frame, columns=["HR"], window_size=2, patient_col="patient_id"
    )
    # Hour 2's mean is (10+20)/2, i.e. this hour and the previous one only.
    np.testing.assert_allclose(
        result["HR_moving_mean_w2"].to_numpy(), [10.0, 15.0, 25.0, 35.0]
    )


def test_expanding_statistics_only_cover_the_stay_so_far() -> None:
    frame = pd.DataFrame(
        {"patient_id": "p1", "ICULOS": [1, 2, 3], "HR": [10.0, 50.0, 30.0]}
    )
    result = feature_engineering.add_expanding_features(
        frame, columns=["HR"], patient_col="patient_id"
    )
    np.testing.assert_allclose(result["HR_expanding_max"].to_numpy(), [10.0, 50.0, 50.0])
    np.testing.assert_allclose(result["HR_expanding_min"].to_numpy(), [10.0, 10.0, 10.0])


def test_delta_is_the_backward_difference() -> None:
    frame = pd.DataFrame(
        {"patient_id": "p1", "ICULOS": [1, 2, 3], "HR": [10.0, 14.0, 11.0]}
    )
    result = feature_engineering.add_delta_features(
        frame, columns=["HR"], lag_hours=1, patient_col="patient_id"
    )
    # First hour has no predecessor, so the configured fill value is used.
    np.testing.assert_allclose(result["HR_delta_lag1h"].to_numpy(), [0.0, 4.0, -3.0])


def test_forward_fill_never_back_fills() -> None:
    """A gap at hour 1 must not be filled from hour 2's later observation."""
    frame = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p1"],
            "ICULOS": [1, 2, 3],
            "Age": [60.0, 60.0, 60.0],
            "Gender": [1.0, 1.0, 1.0],
            "HR": [np.nan, 123.0, np.nan],
        }
    )
    filled = cleaning.forward_fill_impute(frame, columns=["HR"], patient_col="patient_id")

    assert filled["HR"].iloc[0] != 123.0  # not back-filled from hour 2
    assert filled["HR"].iloc[0] == pytest.approx(75.0)  # clinical default instead
    assert filled["HR"].iloc[1] == pytest.approx(123.0)
    assert filled["HR"].iloc[2] == pytest.approx(123.0)  # carried forward


def test_lookback_rows_hold_only_past_observations() -> None:
    frame = pd.DataFrame(
        {"patient_id": "p1", "ICULOS": [1, 2, 3], "HR": [10.0, 20.0, 30.0]}
    )
    matrix, names = add_lookback(frame, ["HR"], hours=3, padding=-1.0)

    assert names == ["HR__t-0", "HR__t-1", "HR__t-2"]
    np.testing.assert_allclose(
        matrix,
        np.array([[10, -1, -1], [20, 10, -1], [30, 20, 10]], dtype=np.float32),
    )


# --------------------------------------------------------------------------
# End-to-end with the real project configuration
# --------------------------------------------------------------------------


def test_model_input_for_hour_t_is_unchanged_by_later_hours(multi_patient_frame, schema) -> None:
    """The strongest form: truncate the stay, extend it, compare model inputs."""
    config = load_config()
    canonical = canonicalize_patient_frame(multi_patient_frame)
    fitted = fit_preprocessor(canonical, config, schema)

    patient = canonical[canonical["patient_id"] == "p000001"].copy()
    truncated = patient[patient["ICULOS"] <= 5].copy()

    extended = truncated.copy()
    for hour in (6, 7):
        future = truncated.iloc[[-1]].copy()
        future["ICULOS"] = hour
        for column in VITALS:
            future[column] = EXTREME
        extended = pd.concat([extended, future], ignore_index=True)

    from_truncated = build_model_matrix(truncated, fitted, config)
    from_extended = build_model_matrix(extended, fitted, config)

    assert len(from_extended.matrix) == len(from_truncated.matrix) + 2
    np.testing.assert_allclose(
        from_extended.matrix[: len(from_truncated.matrix)],
        from_truncated.matrix,
        err_msg="model inputs for earlier ICU hours changed when future hours were added",
    )
