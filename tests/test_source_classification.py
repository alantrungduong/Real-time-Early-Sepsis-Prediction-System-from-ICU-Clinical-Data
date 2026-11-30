"""Cohort identity: every patient must be attributable to hospital system A or B.

`source` is evaluation/provenance metadata, not a model feature — these tests
also pin that it never reaches the model.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.pipelines.config import load_schema
from src.pipelines.processing.feature_builder import model_feature_columns
from src.pipelines.processing.silver_pipeline import (
    SET_B_ID_FLOOR,
    UNKNOWN_SOURCE,
    _read_patient,
    classify_source,
)


@pytest.mark.parametrize(
    ("patient_id", "expected"),
    [
        ("p000001", "A"),   # Set A lower bound in the official corpus
        ("p000003", "A"),
        ("p020643", "A"),   # Set A upper bound
        ("p099999", "A"),   # last id below the Set B floor
        ("p100000", "B"),   # the floor itself belongs to Set B
        ("p100001", "B"),   # Set B lower bound in the official corpus
        ("p120000", "B"),   # Set B upper bound
    ],
)
def test_patient_id_maps_to_hospital_system(patient_id: str, expected: str) -> None:
    assert classify_source(patient_id) == expected


@pytest.mark.parametrize(
    "patient_id",
    ["", "x000001", "patient1", "p", "pABCDEF", "000001", "p00 0001"],
)
def test_unrecognised_ids_are_reported_not_guessed(patient_id: str) -> None:
    assert classify_source(patient_id) == UNKNOWN_SOURCE


def test_set_b_floor_is_the_only_boundary() -> None:
    assert classify_source(f"p{SET_B_ID_FLOOR - 1:06d}") == "A"
    assert classify_source(f"p{SET_B_ID_FLOOR:06d}") == "B"


def test_committed_demo_files_are_labelled_by_set(tmp_path) -> None:
    """A training_setA file resolves to A and a training_setB file to B.

    Uses three files of the official corpus; they are no longer committed and
    appear in data/raw/ after scripts/download_physionet_data.ps1.
    """
    schema = load_schema()
    from src.shared.paths import PROJECT_ROOT

    cases = {
        PROJECT_ROOT / "data" / "raw" / "training_setA" / "p000001.psv": "A",
        PROJECT_ROOT / "data" / "raw" / "training_setA" / "p000003.psv": "A",
        PROJECT_ROOT / "data" / "raw" / "training_setB" / "p100001.psv": "B",
    }
    if not all(path.is_file() for path in cases):
        pytest.skip("PhysioNet corpus not downloaded into data/raw/")
    for path, expected in cases.items():
        frame = _read_patient(path, schema)
        assert set(frame["source"].unique()) == {expected}, path.name


def test_source_is_not_a_model_feature() -> None:
    """Cohort identity must stay out of the model input."""
    schema = load_schema()
    frame = pd.DataFrame(
        {
            "patient_id": ["p000001"],
            "source": ["A"],
            schema["label_column"]: [0],
            "HR": [80.0],
            "ICULOS": [1],
        }
    )
    columns = model_feature_columns(frame, schema)
    assert "source" not in columns
    assert "patient_id" not in columns
    assert schema["label_column"] not in columns
    assert "HR" in columns


def test_explicit_source_column_is_not_overwritten(tmp_path) -> None:
    """A canonical CSV that already carries `source` keeps its own value."""
    schema = load_schema()
    path = tmp_path / "batch.csv"
    path.write_text(
        "patient_id,source,ICULOS,SepsisLabel\np000001,custom,1,0\n", encoding="utf-8"
    )
    frame = _read_patient(path, schema)
    assert frame["source"].tolist() == ["custom"]
