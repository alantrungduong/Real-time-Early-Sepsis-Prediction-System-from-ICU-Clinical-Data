"""Deterministic, versioned patient-level development / hold-out split.

The retraining DAG draws a fresh random split on every run, so metrics from two
model versions are computed on different test sets and are not comparable. This
module produces a *frozen* split instead: the same patients land in the same
side of the partition on every machine, for every run, forever.

Design notes:

* **Patient-level, never row-level.** A patient's entire stay is on exactly one
  side, so no ICU hour of a hold-out patient can influence training.
* **Stratified by ``(source, ever_septic)``.** Set A and Set B are different
  hospital systems with different sepsis prevalence (8.80% vs 5.71%), so
  stratifying on cohort as well as outcome keeps both representative.
* **Seeded with `numpy.random.Generator(PCG64)`, not `hash()`.** Python's
  builtin `hash()` for strings is salted per process (`PYTHONHASHSEED`), so a
  split built on it would not reproduce. Stratum seeds are derived with SHA-256,
  which is stable everywhere.
* **CSV assignment + JSON metadata.** Spark reads the CSV natively, and the
  file diffs cleanly in review.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipelines.processing.silver_pipeline import classify_source

#: Columns of the patient manifest, in order.
MANIFEST_COLUMNS = ["patient_id", "source", "ever_septic", "n_hours", "split"]

DEVELOPMENT = "development"
HOLDOUT = "holdout"


def _stratum_seed(base_seed: int, stratum: tuple[Any, ...]) -> int:
    """Derive a stable per-stratum seed. SHA-256 keeps this reproducible."""
    key = f"{base_seed}|" + "|".join(str(part) for part in stratum)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_patient_manifest(raw_dir: str | Path) -> pd.DataFrame:
    """Scan the raw corpus and summarise every patient.

    Reads only the label column, so this stays fast over 40k files and never
    materialises the full corpus.
    """
    root = Path(raw_dir)
    paths = sorted(root.rglob("*.psv"), key=lambda p: p.stem)
    if not paths:
        raise FileNotFoundError(f"No .psv files found under {root}")

    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            header = handle.readline().rstrip("\r\n").split("|")
            try:
                label_index = header.index("SepsisLabel")
            except ValueError as exc:
                raise ValueError(f"{path} has no SepsisLabel column") from exc
            n_hours = 0
            positives = 0
            for line in handle:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                n_hours += 1
                if line.split("|")[label_index].strip() in ("1", "1.0"):
                    positives += 1
        records.append(
            {
                "patient_id": path.stem,
                "source": classify_source(path.stem),
                "ever_septic": int(positives > 0),
                "n_hours": n_hours,
                "n_positive_hours": positives,
            }
        )

    manifest = pd.DataFrame.from_records(records)
    duplicated = manifest["patient_id"].duplicated()
    if duplicated.any():
        offenders = manifest.loc[duplicated, "patient_id"].head(5).tolist()
        raise ValueError(f"Duplicate patient ids in the raw corpus: {offenders}")
    return manifest.sort_values("patient_id", kind="stable").reset_index(drop=True)


def assign_holdout(
    manifest: pd.DataFrame,
    seed: int,
    holdout_fraction: float,
    strata_columns: list[str],
) -> pd.DataFrame:
    """Assign each patient to development or hold-out, deterministically.

    Within each stratum the patients are sorted by id, permuted with a
    stratum-specific seeded generator, and the first ``round(n * fraction)``
    become hold-out. Sorting first is what makes the result independent of the
    order the manifest happened to be built in.
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")
    missing = [column for column in strata_columns if column not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest is missing strata columns: {missing}")

    assigned = manifest.copy()
    assigned["split"] = DEVELOPMENT

    for stratum, group in assigned.groupby(strata_columns, sort=True):
        stratum_key = stratum if isinstance(stratum, tuple) else (stratum,)
        ordered = group.sort_values("patient_id", kind="stable")
        rng = np.random.default_rng(_stratum_seed(seed, stratum_key))
        permutation = rng.permutation(len(ordered))
        n_holdout = int(round(len(ordered) * holdout_fraction))
        # Never empty a non-trivial stratum, and never take all of it.
        if len(ordered) >= 2:
            n_holdout = min(max(n_holdout, 1), len(ordered) - 1)
        holdout_positions = permutation[:n_holdout]
        assigned.loc[ordered.index[holdout_positions], "split"] = HOLDOUT

    return assigned


def _distribution(frame: pd.DataFrame, column: str) -> dict[str, int]:
    return {str(key): int(value) for key, value in frame[column].value_counts().items()}


def summarise_split(assigned: pd.DataFrame) -> dict[str, Any]:
    """Counts and distributions used for both the manifest and the report."""
    summary: dict[str, Any] = {
        "n_patients": int(len(assigned)),
        "n_rows": int(assigned["n_hours"].sum()),
    }
    for split_name in (DEVELOPMENT, HOLDOUT):
        part = assigned[assigned["split"] == split_name]
        septic = part[part["ever_septic"] == 1]
        summary[split_name] = {
            "n_patients": int(len(part)),
            "n_rows": int(part["n_hours"].sum()),
            "n_septic_patients": int(len(septic)),
            "n_non_septic_patients": int(len(part) - len(septic)),
            "septic_rate": round(float(len(septic) / len(part)), 6) if len(part) else 0.0,
            "source_distribution": _distribution(part, "source"),
            "septic_by_source": {
                str(source): int(group["ever_septic"].sum())
                for source, group in part.groupby("source", sort=True)
            },
        }
    return summary


def write_split(
    assigned: pd.DataFrame,
    output_dir: str | Path,
    split_version: str,
    seed: int,
    holdout_fraction: float,
    strata_columns: list[str],
    dataset_digest: str | None = None,
    dataset_version: str | None = None,
) -> dict[str, Path]:
    """Persist the assignment CSV and its JSON metadata."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    csv_path = directory / f"{split_version}_patients.csv"
    json_path = directory / f"{split_version}.json"

    table = assigned[MANIFEST_COLUMNS].sort_values("patient_id", kind="stable")
    table.to_csv(csv_path, index=False, lineterminator="\n")

    assignment_digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    metadata = {
        "split_version": split_version,
        "seed": seed,
        "strategy": (
            "patient-level stratified hold-out; within each "
            f"({', '.join(strata_columns)}) stratum patients are sorted by id, "
            "permuted with numpy PCG64 seeded from sha256(seed|stratum), and the "
            "first round(n*fraction) are assigned to hold-out"
        ),
        "holdout_fraction": holdout_fraction,
        "strata_columns": list(strata_columns),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "dataset_digest": dataset_digest,
        "assignment_csv": csv_path.name,
        "assignment_sha256": f"sha256:{assignment_digest}",
        "counts": summarise_split(assigned),
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"csv": csv_path, "json": json_path}


def load_split(split_dir: str | Path, split_version: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a frozen split, verifying the CSV still matches its recorded digest."""
    directory = Path(split_dir)
    json_path = directory / f"{split_version}.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"No frozen split metadata at {json_path}")
    metadata = json.loads(json_path.read_text(encoding="utf-8"))

    csv_path = directory / metadata["assignment_csv"]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split assignment file missing: {csv_path}")

    recorded = metadata.get("assignment_sha256", "")
    actual = "sha256:" + hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if recorded and recorded != actual:
        raise ValueError(
            f"Frozen split {split_version} has been modified: "
            f"expected {recorded}, found {actual}"
        )

    table = pd.read_csv(csv_path, dtype={"patient_id": str, "source": str})
    return table, metadata


def split_patient_ids(table: pd.DataFrame, split_name: str) -> set[str]:
    """Patient ids on one side of the frozen split."""
    return set(table.loc[table["split"] == split_name, "patient_id"].astype(str))
