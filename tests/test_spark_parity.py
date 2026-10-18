"""The PySpark port must reproduce the frozen Pandas pipeline, family by family.

The sample deliberately includes the cases most likely to expose a port bug:
the shortest and longest ICU stays, septic patients, both hospital systems, and
synthetic edge cases (one-row and two-row stays, a stay with SBP/Resp never
measured, a stay with no Age, and physiologically impossible values that must
be *retained*, not clipped, because the frozen model was trained on them).

When the frozen reference model is not present (it is not committed), the
feature families are still checked using a preprocessor fitted on the sample
itself, and only the prediction tests are skipped.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark", reason="PySpark is not installed")
if shutil.which("java") is None and not __import__("os").environ.get("JAVA_HOME"):
    pytest.skip("Java is required for PySpark", allow_module_level=True)

from src.bigdata import features, inference, parity  # noqa: E402
from src.bigdata.schema import raw_columns  # noqa: E402
from src.shared.paths import PROJECT_ROOT  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST = PROJECT_ROOT / "artifacts" / "splits" / "holdout_v1_patients.csv"
FROZEN_MODEL = PROJECT_ROOT / "artifacts" / "models" / "reference_baseline_v1"


def _corpus_sample() -> list[Path]:
    files = {path.stem: path for path in RAW_DIR.rglob("*.psv")}
    if not MANIFEST.is_file() or len(files) < 1000:
        return sorted(files.values())  # fresh clone: the three committed demo patients
    manifest = pd.read_csv(MANIFEST).sort_values("patient_id").reset_index(drop=True)
    picked: list[str] = []
    picked += manifest.nsmallest(4, "n_hours")["patient_id"].tolist()
    picked += manifest.nlargest(3, "n_hours")["patient_id"].tolist()
    septic = manifest[manifest["ever_septic"] == 1]
    picked += septic.iloc[:: max(1, len(septic) // 25)]["patient_id"].tolist()[:25]
    for source in ("A", "B"):
        cohort = manifest[manifest["source"] == source]
        picked += cohort.iloc[:: max(1, len(cohort) // 55)]["patient_id"].tolist()[:55]
    return [files[pid] for pid in dict.fromkeys(picked) if pid in files]


def _write_psv(path: Path, rows: list[dict[str, str]]) -> Path:
    columns = raw_columns()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="|", lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(column, "NaN") for column in columns])
    return path


def _edge_cases(directory: Path, template: Path) -> list[Path]:
    with template.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))
    first_six = [dict(row) for row in rows[:6]]
    no_vitals = [{**row, "SBP": "NaN", "Resp": "NaN"} for row in first_six]
    no_age = [{**row, "Age": "NaN"} for row in first_six]
    impossible = [dict(row) for row in first_six]
    impossible[1].update({"HR": "350", "Temp": "12.5", "O2Sat": "5"})
    impossible[3].update({"HR": "-4"})
    return [
        _write_psv(directory / "p099991.psv", first_six[:1]),
        _write_psv(directory / "p099992.psv", first_six[:2]),
        _write_psv(directory / "p099993.psv", no_vitals),
        _write_psv(directory / "p099994.psv", no_age),
        _write_psv(directory / "p199995.psv", impossible),
    ]


@pytest.fixture(scope="module")
def spark():
    from src.bigdata.session import get_spark

    session = get_spark("parity-tests", master="local[4]", ui=False, shuffle_partitions=4)
    yield session
    session.stop()


@pytest.fixture(scope="module")
def sample_paths(tmp_path_factory) -> list[Path]:
    corpus = _corpus_sample()
    if not corpus:
        pytest.skip("No raw patient files available")
    edge_dir = tmp_path_factory.mktemp("edge_cases")
    return [*corpus, *_edge_cases(edge_dir, corpus[0])]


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


@pytest.fixture(scope="module")
def model(sample_paths, tmp_path_factory) -> inference.FrozenModel:
    if (FROZEN_MODEL / "model.json").is_file():
        return inference.load_frozen_model(FROZEN_MODEL)
    return _test_only_model(sample_paths, tmp_path_factory.mktemp("model"))


@pytest.fixture(scope="module")
def report(spark, sample_paths, model) -> dict:
    return parity.run_parity(spark, sample_paths, model)


def test_sample_covers_the_edge_cases(report, sample_paths) -> None:
    assert report["n_patients"] == len(sample_paths)
    assert report["silver_quality"]["passed"]


def test_row_keys_are_identical_at_every_stage(report) -> None:
    assert all(report["keys_identical"].values()), report["keys_identical"]


def test_silver_reproduces_the_raw_values_exactly(report) -> None:
    family = report["families"]["silver_values"]
    assert family["null_mismatches"] == 0
    assert family["max_abs_diff"] == 0.0
    assert report["source_identical"]


@pytest.mark.parametrize("family", ["imputed_vitals", "delta", "scores", "etco2_mask"])
def test_exact_families_are_bit_identical(report, family) -> None:
    result = report["families"][family]
    assert result["null_mismatches"] == 0, result
    assert result["max_abs_diff"] == 0.0, result


@pytest.mark.parametrize("family", ["moving", "expanding", "standardized_83"])
def test_floating_point_families_agree_to_1e9(report, family) -> None:
    """Rolling/expanding sums are accumulated in a different order than Pandas'
    compensated online algorithm, so these agree to rounding, not bit-for-bit."""
    result = report["families"][family]
    assert result["null_mismatches"] == 0, result
    assert result["max_rel_diff"] <= 1e-9, result


def test_lookback_matrix_is_bitwise_identical(report) -> None:
    matrix = report["lookback_matrix"]
    assert matrix["shape_reference"] == matrix["shape_spark"]
    assert matrix["shape_reference"][1] == 415
    assert matrix["feature_names_identical"]
    assert matrix["cells_bitwise_different"] == 0, matrix


def test_predictions_are_identical(report) -> None:
    predictions = report["predictions"]
    assert predictions["probabilities_bitwise_different"] == 0, predictions
    assert predictions["label_disagreements"] == 0, predictions


def test_impossible_values_are_retained_not_clipped(spark, sample_paths) -> None:
    from src.bigdata import bronze, silver

    edge = [path for path in sample_paths if path.stem == "p199995"]
    frame = silver.bronze_to_silver(bronze.read_raw_psv(spark, [edge[0].as_posix()], batch_id="t"))
    values = frame.orderBy("ICULOS").select("HR", "Temp", "O2Sat").toPandas()
    assert values.loc[1, "HR"] == 350.0 and values.loc[1, "Temp"] == 12.5 and values.loc[1, "O2Sat"] == 5.0
    assert values.loc[3, "HR"] == -4.0


def test_spark_features_do_not_depend_on_input_order(spark, sample_paths, model) -> None:
    from src.bigdata import bronze, silver

    subset = sample_paths[:20]

    def gold(paths):
        typed = silver.bronze_to_silver(bronze.read_raw_psv(spark, [p.as_posix() for p in paths], batch_id="o"))
        frame = features.build_feature_frame(
            typed.drop("ingest_row_id"), model.fitted, model.config, keep=["patient_id", "ICULOS"]
        )
        return frame.toPandas().sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)

    forward, backward = gold(subset), gold(list(reversed(subset)))
    assert forward[["patient_id", "ICULOS"]].equals(backward[["patient_id", "ICULOS"]])
    assert np.array_equal(np.stack(forward["features"]), np.stack(backward["features"]))


def test_lookback_names_follow_the_pandas_order() -> None:
    columns = ["a", "b", "c"]
    assert features.lookback_feature_names(columns, 2) == ["a__t-0", "b__t-0", "c__t-0", "a__t-1", "b__t-1", "c__t-1"]
