"""The frozen development / hold-out split must never drift.

If any of these fail, previously reported baseline metrics are no longer
comparable to new ones, because they would have been measured on a different
cohort.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.pipelines.config import load_config, resolve_project_path
from src.pipelines.splits.holdout import (
    DEVELOPMENT,
    HOLDOUT,
    assign_holdout,
    load_split,
    split_patient_ids,
    summarise_split,
    write_split,
)

EXPECTED_TOTAL_PATIENTS = 40_336
EXPECTED_DEVELOPMENT = 32_269
EXPECTED_HOLDOUT = 8_067


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def frozen(config):
    split_dir = resolve_project_path(config["holdout"]["manifest_dir"])
    version = config["holdout"]["split_version"]
    if not (split_dir / f"{version}.json").is_file():
        pytest.skip("Frozen split not built; run scripts/create_frozen_holdout.py")
    if not (split_dir / f"{version}_patients.csv").is_file():
        # The per-patient assignment file is deliberately not redistributed (see NOTICE).
        pytest.skip(f"{version}_patients.csv not built locally; run scripts/create_frozen_holdout.py")
    table, metadata = load_split(split_dir, version)
    return {"table": table, "metadata": metadata}


def _synthetic_manifest(n_per_stratum: int = 50) -> pd.DataFrame:
    rows = []
    counter = 0
    for source in ("A", "B"):
        for ever_septic in (0, 1):
            for _ in range(n_per_stratum):
                counter += 1
                offset = 0 if source == "A" else 100_000
                rows.append(
                    {
                        "patient_id": f"p{offset + counter:06d}",
                        "source": source,
                        "ever_septic": ever_septic,
                        "n_hours": 20 + (counter % 30),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_assignment_is_deterministic_for_a_fixed_seed() -> None:
    manifest = _synthetic_manifest()
    first = assign_holdout(manifest, seed=42, holdout_fraction=0.2, strata_columns=["source", "ever_septic"])
    second = assign_holdout(manifest, seed=42, holdout_fraction=0.2, strata_columns=["source", "ever_septic"])
    pd.testing.assert_frame_equal(first, second)


def test_assignment_is_independent_of_input_row_order() -> None:
    """Reproducibility must not depend on how the manifest was built."""
    manifest = _synthetic_manifest()
    shuffled = manifest.sample(frac=1.0, random_state=7).reset_index(drop=True)

    ordered = assign_holdout(manifest, 42, 0.2, ["source", "ever_septic"])
    from_shuffled = assign_holdout(shuffled, 42, 0.2, ["source", "ever_septic"])

    left = ordered[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    right = from_shuffled[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_a_different_seed_produces_a_different_partition() -> None:
    manifest = _synthetic_manifest()
    a = assign_holdout(manifest, 42, 0.2, ["source", "ever_septic"])
    b = assign_holdout(manifest, 43, 0.2, ["source", "ever_septic"])
    assert not a["split"].equals(b["split"])


def test_rebuilding_reproduces_the_stored_split(frozen, config) -> None:
    """The committed split must still be what the code generates today."""
    from src.pipelines.splits.holdout import build_patient_manifest

    raw_dir = resolve_project_path(config["data"]["raw_dir"])
    n_files = sum(1 for _ in raw_dir.rglob("*.psv"))
    if n_files < EXPECTED_TOTAL_PATIENTS:
        pytest.skip(f"Full corpus not present ({n_files} files); cannot rebuild the split")

    holdout_config = config["holdout"]
    rebuilt = assign_holdout(
        build_patient_manifest(raw_dir),
        seed=int(holdout_config["seed"]),
        holdout_fraction=float(holdout_config["holdout_fraction"]),
        strata_columns=list(holdout_config["strata_columns"]),
    )
    left = rebuilt[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    right = frozen["table"][["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


# --------------------------------------------------------------------------
# Partition integrity
# --------------------------------------------------------------------------


def test_no_patient_appears_in_both_sides(frozen) -> None:
    table = frozen["table"]
    development = split_patient_ids(table, DEVELOPMENT)
    holdout = split_patient_ids(table, HOLDOUT)
    assert development & holdout == set()


def test_union_covers_the_whole_corpus_exactly_once(frozen) -> None:
    table = frozen["table"]
    assert len(table) == EXPECTED_TOTAL_PATIENTS
    assert table["patient_id"].nunique() == EXPECTED_TOTAL_PATIENTS
    assert not table["patient_id"].duplicated().any()
    assert set(table["split"].unique()) == {DEVELOPMENT, HOLDOUT}
    assert len(split_patient_ids(table, DEVELOPMENT)) + len(split_patient_ids(table, HOLDOUT)) == EXPECTED_TOTAL_PATIENTS


def test_expected_split_sizes(frozen) -> None:
    counts = frozen["table"]["split"].value_counts()
    assert counts[DEVELOPMENT] == EXPECTED_DEVELOPMENT
    assert counts[HOLDOUT] == EXPECTED_HOLDOUT


# --------------------------------------------------------------------------
# Stratification
# --------------------------------------------------------------------------


def test_source_proportions_are_preserved(frozen) -> None:
    table = frozen["table"]
    overall = table["source"].value_counts(normalize=True)
    for split_name in (DEVELOPMENT, HOLDOUT):
        part = table[table["split"] == split_name]["source"].value_counts(normalize=True)
        for source in overall.index:
            assert part[source] == pytest.approx(overall[source], abs=0.005), source


def test_septic_proportions_are_preserved(frozen) -> None:
    table = frozen["table"]
    overall = float(table["ever_septic"].mean())
    for split_name in (DEVELOPMENT, HOLDOUT):
        part = float(table[table["split"] == split_name]["ever_septic"].mean())
        assert part == pytest.approx(overall, abs=0.005), split_name


def test_every_source_and_outcome_combination_is_present_on_both_sides(frozen) -> None:
    table = frozen["table"]
    for split_name in (DEVELOPMENT, HOLDOUT):
        part = table[table["split"] == split_name]
        strata = set(map(tuple, part[["source", "ever_septic"]].drop_duplicates().to_numpy()))
        assert strata == {("A", 0), ("A", 1), ("B", 0), ("B", 1)}, split_name


def test_every_patient_has_a_known_cohort(frozen) -> None:
    assert set(frozen["table"]["source"].unique()) == {"A", "B"}


# --------------------------------------------------------------------------
# Manifest loading and tamper detection
# --------------------------------------------------------------------------


def test_manifest_metadata_records_the_split_design(frozen, config) -> None:
    metadata = frozen["metadata"]
    assert metadata["split_version"] == config["holdout"]["split_version"]
    assert metadata["seed"] == config["holdout"]["seed"]
    assert metadata["holdout_fraction"] == config["holdout"]["holdout_fraction"]
    assert metadata["strata_columns"] == config["holdout"]["strata_columns"]
    assert metadata["assignment_sha256"].startswith("sha256:")
    assert metadata["counts"][DEVELOPMENT]["n_patients"] == EXPECTED_DEVELOPMENT
    assert metadata["counts"][HOLDOUT]["n_patients"] == EXPECTED_HOLDOUT
    assert "created_at" in metadata and "strategy" in metadata


def test_a_tampered_assignment_file_is_refused(tmp_path) -> None:
    manifest = _synthetic_manifest()
    assigned = assign_holdout(manifest, 42, 0.2, ["source", "ever_septic"])
    write_split(assigned, tmp_path, "holdout_test", 42, 0.2, ["source", "ever_septic"])

    csv_path = tmp_path / "holdout_test_patients.csv"
    content = csv_path.read_text(encoding="utf-8").replace(
        f",{DEVELOPMENT}\n", f",{HOLDOUT}\n", 1
    )
    csv_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="has been modified"):
        load_split(tmp_path, "holdout_test")


def test_round_trip_preserves_the_assignment(tmp_path) -> None:
    manifest = _synthetic_manifest()
    assigned = assign_holdout(manifest, 42, 0.2, ["source", "ever_septic"])
    write_split(assigned, tmp_path, "holdout_test", 42, 0.2, ["source", "ever_septic"])

    table, _ = load_split(tmp_path, "holdout_test")
    expected = assigned[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    actual = table[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual)


def test_summary_counts_are_internally_consistent(frozen) -> None:
    counts = frozen["metadata"]["counts"]
    assert counts[DEVELOPMENT]["n_patients"] + counts[HOLDOUT]["n_patients"] == counts["n_patients"]
    assert counts[DEVELOPMENT]["n_rows"] + counts[HOLDOUT]["n_rows"] == counts["n_rows"]
    for split_name in (DEVELOPMENT, HOLDOUT):
        part = counts[split_name]
        assert part["n_septic_patients"] + part["n_non_septic_patients"] == part["n_patients"]
        assert sum(part["source_distribution"].values()) == part["n_patients"]


# --------------------------------------------------------------------------
# Evaluation cohort separation
# --------------------------------------------------------------------------


def test_holdout_patients_are_absent_from_development(frozen) -> None:
    """The property every reported hold-out metric depends on."""
    table = frozen["table"]
    development = split_patient_ids(table, DEVELOPMENT)
    for patient_id in list(split_patient_ids(table, HOLDOUT))[:500]:
        assert patient_id not in development


def test_invalid_fractions_are_refused() -> None:
    manifest = _synthetic_manifest()
    for fraction in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="holdout_fraction"):
            assign_holdout(manifest, 42, fraction, ["source", "ever_septic"])


def test_missing_strata_columns_are_refused() -> None:
    manifest = _synthetic_manifest()
    with pytest.raises(ValueError, match="missing strata columns"):
        assign_holdout(manifest, 42, 0.2, ["source", "not_a_column"])
