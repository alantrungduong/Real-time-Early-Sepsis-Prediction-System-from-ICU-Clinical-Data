"""Spark port of the frozen feature pipeline (``transform_patients`` + ``add_lookback``).

Each function mirrors one Pandas function and is held to it by
``tests/test_spark_parity.py``. The Pandas source is the specification; where
the two could plausibly differ, the comment says how the difference is closed.

Invariants carried over from the migration contract:

* Every window is ``partitionBy(patient_id).orderBy(ICULOS)``, so results never
  depend on physical row order and never cross a patient boundary.
* Every frame ends at the current row. No feature reads a later ICU hour, so
  the features are causal and the same code can serve streaming.
* Lags and rolling windows count **rows** within the patient, as Pandas
  ``groupby().rolling()`` / ``diff()`` / ``shift`` do - not ICULOS distance.
* SQL NULL plays the role of Pandas NaN. Silver guarantees no NaN survives.

Each family adds its columns in a single ``withColumns`` call. A ``withColumn``
loop re-analyzes the whole plan on every call; with ~90 columns that cost
109 s of driver time for 30 patients before a single task ran.
"""

from __future__ import annotations

import math
from typing import Any

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from src.bigdata.schema import PATIENT_KEY, TIME_KEY
from src.pipelines.processing.preprocessor import FittedPreprocessor

#: Defaults from cleaning.age_gender_normal_values, used when no fitted
#: (Age, Gender) median exists for a patient.
DEFAULT_NORMAL_VALUES = {"HR": 75.0, "Temp": 37.0, "TEM": 37.0, "O2Sat": 98.0, "SpO2": 98.0}

#: Prefix of the standardized model columns; the raw columns keep their names,
#: because ICULOS is both the row key and a model feature.
Z_PREFIX = "z__"


def patient_window() -> Window:
    return Window.partitionBy(PATIENT_KEY).orderBy(TIME_KEY)


def _rows(start: int, end: int = 0) -> Window:
    return patient_window().rowsBetween(start, end)


def _expanding() -> Window:
    return patient_window().rowsBetween(Window.unboundedPreceding, Window.currentRow)


def _whole_patient() -> Window:
    return patient_window().rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)


def _between(column: Column, low: float, high: float) -> Column:
    """Pandas ``Series.between`` (inclusive on both ends); NULL is False."""
    return (column >= low) & (column <= high)


# ---------------------------------------------------------------- imputation

def _age_gender_key(age: Column, gender: Column) -> Column:
    # Integer key instead of a double-equality join: robust to a last-bit
    # difference between the Pandas and the JVM decimal parser.
    return F.round(age * F.lit(1_000_000.0)).cast("long") * F.lit(10) + F.round(gender).cast("long")


def _python_age_gender_key(age: float, gender: float) -> int:
    return int(round(age * 1_000_000.0)) * 10 + int(round(gender))


def _fallback_table(spark, fitted: FittedPreprocessor, impute_columns: list[str]) -> DataFrame:
    """One row per fitted (Age, Gender) group: integer key + per-column median.

    Built with a single ``createDataFrame`` call. An equivalent ``create_map``
    literal costs one py4j round trip per entry, which measured 90 s of driver
    time for this table alone.
    """
    rows = []
    for (age_value, gender_value), medians in fitted.age_gender_values.items():
        if math.isnan(age_value) or math.isnan(gender_value):
            continue
        rows.append(
            (_python_age_gender_key(age_value, gender_value),
             *[float(medians[c]) if c in medians else None for c in impute_columns])
        )
    schema = "_ag_key long, " + ", ".join(f"_fit_{c} double" for c in impute_columns)
    return spark.createDataFrame(rows, schema)


def impute_vitals(frame: DataFrame, fitted: FittedPreprocessor, impute_columns: list[str]) -> DataFrame:
    """``cleaning.forward_fill_impute``: per-patient forward fill, then the fitted
    (Age, Gender) median, then the clinical default.

    Pandas takes the patient's *first non-null* Age and Gender; so does this.
    A NaN key in the fitted table can never be matched by a Python dict lookup
    (NaN != NaN), so such keys are dropped here to give the same result. A
    column the matched group has no median for falls back to the default, as
    ``age_gender_normal_values`` does.
    """
    age = F.first("Age", ignorenulls=True).over(_whole_patient())
    gender = F.first("Gender", ignorenulls=True).over(_whole_patient())
    keyed = frame.withColumn("_ag_key", _age_gender_key(age, gender))
    table = _fallback_table(frame.sparkSession, fitted, impute_columns)
    joined = keyed.join(F.broadcast(table), on="_ag_key", how="left")

    replacements = {
        column: F.coalesce(
            F.last(column, ignorenulls=True).over(_expanding()),
            F.col(f"_fit_{column}"),
            F.lit(DEFAULT_NORMAL_VALUES.get(column, 0.0)),
        )
        for column in impute_columns
    }
    return joined.withColumns(replacements).drop("_ag_key", *[f"_fit_{c}" for c in impute_columns])


# ---------------------------------------------------------------- feature families

def add_moving_features(frame: DataFrame, columns: list[str], window_size: int) -> DataFrame:
    """``add_moving_features``: trailing mean, sample variance and OLS slope.

    ``min_periods=1`` in Pandas means "over the non-null values present", which
    is what SQL ``avg`` / ``var_samp`` / ``sum`` already do. The slope is the same
    closed form as ``_rolling_slope_vectorized`` over the 0-based row position.
    """
    trailing = _rows(-(window_size - 1))
    with_position = frame.withColumn(
        "_pos", (F.row_number().over(patient_window()) - 1).cast("double")
    )
    position = F.col("_pos")
    length = F.least(position + 1.0, F.lit(float(window_size)))
    start = position - length + 1.0

    added = {}
    for column in columns:
        y = F.col(column)
        observed = y.isNotNull()
        t_observed = F.when(observed, position)
        n = F.sum(observed.cast("double")).over(trailing)
        sum_t = F.sum(t_observed).over(trailing)
        sum_tt = F.sum(t_observed * t_observed).over(trailing)
        sum_y = F.sum(y).over(trailing)
        sum_ty = F.sum(t_observed * y).over(trailing)
        sum_x = sum_t - n * start
        sum_xx = sum_tt - 2.0 * start * sum_t + n * start * start
        sum_xy = sum_ty - start * sum_y
        denominator = n * sum_xx - sum_x * sum_x
        slope = F.when((n >= 2) & (denominator > 0), (n * sum_xy - sum_x * sum_y) / denominator)
        added[f"{column}_moving_mean_w{window_size}"] = F.avg(y).over(trailing)
        added[f"{column}_moving_var_w{window_size}"] = F.var_samp(y).over(trailing)
        added[f"{column}_moving_slope_w{window_size}"] = slope
    return with_position.withColumns(added).drop("_pos")


def add_delta_features(frame: DataFrame, columns: list[str], lag_hours: int) -> DataFrame:
    """``add_delta_features``: row-lag difference, missing treated as 0."""
    added = {}
    for column in columns:
        delta = F.col(column) - F.lag(column, lag_hours).over(patient_window())
        added[f"{column}_delta_lag{lag_hours}h"] = F.coalesce(delta, F.lit(0.0))
    return frame.withColumns(added)


def add_partial_qsofa(frame: DataFrame) -> DataFrame:
    """``add_partial_qsofa``: SBP < 100 plus Resp >= 20; missing counts as 0."""
    score = F.when(F.col("SBP") < 100, 1).otherwise(0) + F.when(F.col("Resp") >= 20, 1).otherwise(0)
    return frame.withColumn("partial_qSOFA", score)


def _first_match(rules: list[tuple[Column, int]]) -> Column:
    """``np.select(conditions, scores, default=0)`` - the first true rule wins."""
    expression = None
    for condition, score in rules:
        expression = F.when(condition, score) if expression is None else expression.when(condition, score)
    return expression.otherwise(0)


def add_news(frame: DataFrame) -> DataFrame:
    """``add_news``: partial NEWS from the five available observations.

    The rule boundaries are copied verbatim, gaps included: a value such as
    Resp = 11.5 matches no rule and scores 0 in Pandas, and so it does here.
    """
    resp, o2, sbp, hr, temp = (F.col(name) for name in ("Resp", "O2Sat", "SBP", "HR", "Temp"))
    components = {
        "NEWS_resp": _first_match(
            [(resp <= 8, 3), (_between(resp, 9, 11), 1), (_between(resp, 12, 20), 0),
             (_between(resp, 21, 24), 2), (resp >= 25, 3)]
        ),
        "NEWS_o2sat": _first_match(
            [(o2 <= 91, 3), (_between(o2, 92, 93), 2), (_between(o2, 94, 95), 1), (o2 >= 96, 0)]
        ),
        "NEWS_sbp": _first_match(
            [(sbp <= 90, 3), (_between(sbp, 91, 100), 2), (_between(sbp, 101, 110), 1),
             (_between(sbp, 111, 219), 0), (sbp >= 220, 3)]
        ),
        "NEWS_hr": _first_match(
            [(hr <= 40, 3), (_between(hr, 41, 50), 1), (_between(hr, 51, 90), 0),
             (_between(hr, 91, 110), 1), (_between(hr, 111, 130), 2), (hr >= 131, 3)]
        ),
        "NEWS_temp": _first_match(
            [(temp <= 35.0, 3), (_between(temp, 35.1, 36.0), 1), (_between(temp, 36.1, 38.0), 0),
             (_between(temp, 38.1, 39.0), 1), (temp >= 39.1, 2)]
        ),
    }
    total = None
    for name in components:
        total = F.col(name) if total is None else total + F.col(name)
    return frame.withColumns(components).withColumn("NEWS", total)


def add_expanding_features(frame: DataFrame, columns: list[str]) -> DataFrame:
    """``add_expanding_features``: running mean / min / max over the stay so far."""
    so_far = _expanding()
    added = {}
    for column in columns:
        added[f"{column}_expanding_mean"] = F.avg(column).over(so_far)
        added[f"{column}_expanding_min"] = F.min(column).over(so_far)
        added[f"{column}_expanding_max"] = F.max(column).over(so_far)
    return frame.withColumns(added)


def add_etco2_mask(frame: DataFrame) -> DataFrame:
    return frame.withColumn("EtCO2_mask", F.col("EtCO2").isNotNull().cast("int"))


def engineer_features(frame: DataFrame, config: dict[str, Any]) -> DataFrame:
    """``feature_builder.engineer_patient_features`` / ``add_all_feature_engineering``."""
    features = config["features"]
    columns = list(features["columns"])
    out = add_moving_features(frame, columns, int(features["moving_window_hours"]))
    out = add_delta_features(out, columns, int(features["delta_lag_hours"]))
    out = add_partial_qsofa(out)
    out = add_news(out)
    out = add_expanding_features(out, columns)
    return add_etco2_mask(out)


# ---------------------------------------------------------------- preprocessing

def standardize(frame: DataFrame, fitted: FittedPreprocessor) -> DataFrame:
    """``transform_patients`` tail: signed log, fitted fill, then z-score.

    The order matters and matches Pandas: log first, *then* fill with the
    fitted mean (which was itself computed on log-transformed training data).
    """
    log_columns = set(fitted.log_columns)
    z_columns = []
    for name in fitted.feature_columns:
        value = F.col(name).cast("double")
        if name in log_columns:
            value = F.signum(value) * F.log1p(F.abs(value))
        value = F.coalesce(value, F.lit(float(fitted.fill_values[name])))
        z_columns.append(
            ((value - F.lit(float(fitted.means[name]))) / F.lit(float(fitted.stds[name]))).alias(
                f"{Z_PREFIX}{name}"
            )
        )
    return frame.select("*", *z_columns)


def transform_features(frame: DataFrame, fitted: FittedPreprocessor, config: dict[str, Any]) -> DataFrame:
    """Silver rows -> imputed -> engineered -> standardized (``z__*`` columns added)."""
    missing = [name for name in ("Age", "Gender", "EtCO2", "SBP", "Resp") if name not in frame.columns]
    if missing:
        raise ValueError(f"Silver frame is missing columns the feature pipeline needs: {missing}")
    impute_columns = list(config["preprocessing"]["impute_columns"])
    imputed = impute_vitals(frame, fitted, impute_columns)
    engineered = engineer_features(imputed, config)
    absent = [name for name in fitted.feature_columns if name not in engineered.columns]
    if absent:
        raise ValueError(f"Feature schema mismatch; missing columns: {absent}")
    return standardize(engineered, fitted)


# ---------------------------------------------------------------- lookback

def lookback_feature_names(feature_columns: list[str], hours: int) -> list[str]:
    """Identical ordering to ``feature_builder.add_lookback``: lag-major."""
    return [f"{column}__t-{lag}" for lag in range(hours) for column in feature_columns]


def lookback_array(feature_columns: list[str], hours: int, padding: float) -> Column:
    """``add_lookback``: the 415-wide float32 vector, as one ``array<float>``.

    Lag ``k`` is the row ``k`` positions earlier in the same patient; positions
    before the first row take ``padding``, exactly as Pandas pre-fills its block.
    """
    window = patient_window()
    parts = []
    for lag in range(hours):
        for name in feature_columns:
            z = F.col(f"{Z_PREFIX}{name}")
            value = z if lag == 0 else F.coalesce(F.lag(z, lag).over(window), F.lit(float(padding)))
            parts.append(value.cast("float"))
    return F.array(*parts)


def build_feature_frame(
    silver: DataFrame,
    fitted: FittedPreprocessor,
    config: dict[str, Any],
    keep: list[str],
) -> DataFrame:
    """Gold feature rows: ``keep`` columns + ``features`` (array<float>, model order)."""
    features = config["features"]
    transformed = transform_features(silver, fitted, config)
    vector = lookback_array(
        list(fitted.feature_columns), int(features["lookback_hours"]), float(features["lookback_padding"])
    )
    return transformed.select(*keep, vector.alias("features"))
