"""The vectorized rolling slope must equal the per-row least-squares reference.

`_rolling_slope` (one `np.polyfit` per row) is the definition of the feature.
`_rolling_slope_vectorized` is what actually runs, because the reference costs
roughly 63% of all feature-engineering time. These tests are what make that
substitution safe: they pin the two to the same numbers, including the awkward
cases — missing values, short windows, patient boundaries and flat series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipelines.processing.feature_engineering import (
    _rolling_slope,
    _rolling_slope_vectorized,
    add_moving_features,
)

#: Slopes are O(1) here, so an absolute tolerance is the meaningful comparison;
#: a relative one explodes on legitimately near-zero slopes.
ABS_TOLERANCE = 1e-9


def _reference(values: pd.Series, window: int, group: pd.Series | None = None) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if group is None:
        return numeric.rolling(window=window, min_periods=1).apply(_rolling_slope, raw=False)
    return numeric.groupby(group, sort=False).transform(
        lambda x: x.rolling(window=window, min_periods=1).apply(_rolling_slope, raw=False)
    )


def _assert_matches_reference(values: pd.Series, window: int, group: pd.Series | None = None) -> None:
    expected = _reference(values, window, group).to_numpy(dtype=float)
    if group is None:
        position = pd.Series(np.arange(len(values), dtype=float), index=values.index)
        actual = _rolling_slope_vectorized(values, position, window)
    else:
        position = pd.Series(values.index, index=values.index).groupby(group, sort=False).cumcount()
        actual = _rolling_slope_vectorized(values, position, window, group_key=group)
    actual = actual.to_numpy(dtype=float)

    np.testing.assert_array_equal(
        np.isnan(expected), np.isnan(actual), err_msg="NaN positions differ"
    )
    both = ~np.isnan(expected)
    np.testing.assert_allclose(actual[both], expected[both], atol=ABS_TOLERANCE, rtol=0)


# --------------------------------------------------------------------------
# Core equivalence
# --------------------------------------------------------------------------


def test_matches_reference_on_a_simple_ramp() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    _assert_matches_reference(values, window=6)


def test_slope_of_a_perfect_ramp_is_the_step_size() -> None:
    values = pd.Series([0.0, 2.0, 4.0, 6.0, 8.0])
    position = pd.Series(np.arange(len(values), dtype=float))
    slope = _rolling_slope_vectorized(values, position, window_size=6)
    assert np.isnan(slope.iloc[0])            # one point: undefined
    np.testing.assert_allclose(slope.iloc[1:].to_numpy(), 2.0, atol=ABS_TOLERANCE)


def test_slope_of_a_flat_series_is_zero() -> None:
    values = pd.Series([5.0] * 8)
    position = pd.Series(np.arange(8, dtype=float))
    slope = _rolling_slope_vectorized(values, position, window_size=6)
    np.testing.assert_allclose(slope.iloc[1:].to_numpy(), 0.0, atol=ABS_TOLERANCE)


def test_descending_series_gives_a_negative_slope() -> None:
    values = pd.Series([10.0, 8.0, 6.0, 4.0])
    position = pd.Series(np.arange(4, dtype=float))
    slope = _rolling_slope_vectorized(values, position, window_size=6)
    assert (slope.iloc[1:] < 0).all()


# --------------------------------------------------------------------------
# Awkward cases
# --------------------------------------------------------------------------


@pytest.mark.parametrize("window", [2, 3, 6, 12])
def test_matches_reference_across_window_sizes(window: int) -> None:
    rng = np.random.default_rng(0)
    _assert_matches_reference(pd.Series(rng.normal(80, 15, 40)), window=window)


def test_matches_reference_with_missing_values() -> None:
    values = pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, 6.0, 7.0, np.nan, 9.0, 10.0])
    _assert_matches_reference(values, window=6)


def test_matches_reference_when_the_series_starts_with_gaps() -> None:
    values = pd.Series([np.nan, np.nan, 3.0, 4.0, 5.0, 6.0])
    _assert_matches_reference(values, window=6)


def test_single_observation_window_is_undefined() -> None:
    """Fewer than two points cannot define a slope — matching polyfit."""
    values = pd.Series([np.nan, 5.0, np.nan, np.nan])
    position = pd.Series(np.arange(4, dtype=float))
    slope = _rolling_slope_vectorized(values, position, window_size=2)
    assert np.isnan(slope.iloc[0])
    assert np.isnan(slope.iloc[1])


def test_all_missing_series_is_all_nan() -> None:
    values = pd.Series([np.nan] * 5)
    position = pd.Series(np.arange(5, dtype=float))
    assert _rolling_slope_vectorized(values, position, window_size=6).isna().all()


def test_matches_reference_on_random_data_with_random_gaps() -> None:
    rng = np.random.default_rng(20260930)
    values = pd.Series(rng.normal(100, 20, 300))
    values[rng.random(300) < 0.35] = np.nan
    _assert_matches_reference(values, window=6)


# --------------------------------------------------------------------------
# Patient grouping
# --------------------------------------------------------------------------


def test_matches_reference_across_patient_groups() -> None:
    rng = np.random.default_rng(7)
    group = pd.Series(["p1"] * 30 + ["p2"] * 25 + ["p3"] * 40)
    values = pd.Series(rng.normal(90, 12, len(group)))
    values[rng.random(len(group)) < 0.25] = np.nan
    _assert_matches_reference(values, window=6, group=group)


def test_window_never_reaches_into_the_previous_patient() -> None:
    """A patient's first hour has no predecessor, so its slope is undefined."""
    frame = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p1", "p2", "p2", "p2"],
            "HR": [10.0, 20.0, 30.0, 100.0, 101.0, 102.0],
        }
    )
    result = add_moving_features(
        frame, columns=["HR"], window_size=6, patient_col="patient_id",
        include_mean=False, include_var=False, include_slope=True,
    )
    slope = result["HR_moving_slope_w6"]
    assert np.isnan(slope.iloc[0])
    assert np.isnan(slope.iloc[3])            # p2's first hour, not continued from p1
    np.testing.assert_allclose(slope.iloc[1:3].to_numpy(), 10.0, atol=ABS_TOLERANCE)
    np.testing.assert_allclose(slope.iloc[4:6].to_numpy(), 1.0, atol=ABS_TOLERANCE)


def test_grouped_result_is_independent_of_group_ordering() -> None:
    """Interleaved patients must not change any patient's slope."""
    rng = np.random.default_rng(3)
    contiguous = pd.DataFrame(
        {
            "patient_id": ["p1"] * 10 + ["p2"] * 10,
            "ICULOS": list(range(1, 11)) * 2,
            "HR": rng.normal(85, 10, 20),
        }
    )
    interleaved = contiguous.iloc[
        [i + offset for i in range(10) for offset in (0, 10)]
    ].reset_index(drop=True)

    from_contiguous = add_moving_features(
        contiguous, columns=["HR"], window_size=6, patient_col="patient_id",
        include_mean=False, include_var=False, include_slope=True,
    )
    from_interleaved = add_moving_features(
        interleaved, columns=["HR"], window_size=6, patient_col="patient_id",
        include_mean=False, include_var=False, include_slope=True,
    )

    left = from_contiguous.set_index(["patient_id", "ICULOS"])["HR_moving_slope_w6"].sort_index()
    right = from_interleaved.set_index(["patient_id", "ICULOS"])["HR_moving_slope_w6"].sort_index()
    pd.testing.assert_series_equal(left, right, atol=ABS_TOLERANCE, check_names=False)


# --------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------


def test_matches_reference_on_committed_demo_patients() -> None:
    from src.pipelines.config import load_config, load_schema
    from src.pipelines.processing.feature_builder import canonicalize_patient_frame
    from src.pipelines.processing.silver_pipeline import _read_patient
    from src.shared.paths import PROJECT_ROOT

    config = load_config()
    schema = load_schema()
    paths = sorted((PROJECT_ROOT / "data" / "raw").rglob("*.psv"))[:3]
    if not paths:
        pytest.skip("No raw patient files available")

    frame = canonicalize_patient_frame(
        pd.concat([_read_patient(path, schema) for path in paths], ignore_index=True)
    )
    window = int(config["features"]["moving_window_hours"])
    for column in config["features"]["columns"]:
        _assert_matches_reference(frame[column], window=window, group=frame["patient_id"])
