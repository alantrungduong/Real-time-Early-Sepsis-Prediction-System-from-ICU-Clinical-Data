"""Phase 2 simulation split, nested inside the frozen ``holdout_v1`` development set.

Cohorts (patient-disjoint by construction, one label per patient):

* ``holdout``      inherited from holdout_v1, byte-for-byte; never used for
                   fitting, tuning, threshold choice, retraining or promotion.
* ``train``        model fitting (and Phase 2 preprocessor fitting).
* ``calibration``  decision-threshold selection only.
* ``promotion``    champion selection and champion–challenger promotion only.
* ``replay_w1/2``  replayed through Kafka; their labels arrive later through
                   the delayed-outcome stream and only then may enter a
                   retraining snapshot.

Assignment is stratified by ``(source, ever_septic)`` and seeded per stratum,
so it is deterministic and independent of row order.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.phase2.config import SPLIT_DIR, load_phase2_config, read_json, sha256_text, write_json

HOLDOUT = "holdout"
TRAIN, CALIBRATION, PROMOTION = "train", "calibration", "promotion"
FIT_COHORTS = (TRAIN,)
NEVER_TRAIN = (HOLDOUT, CALIBRATION, PROMOTION)


def _holdout_table() -> pd.DataFrame:
    from src.pipelines.config import load_config, resolve_project_path
    from src.pipelines.splits.holdout import load_split

    config = load_config()
    table, _ = load_split(resolve_project_path(config["holdout"]["manifest_dir"]),
                          config["holdout"]["split_version"])
    return table


def _stratum_seed(seed: int, stratum: tuple[Any, ...]) -> int:
    digest = hashlib.sha256(f"{seed}|{stratum}".encode()).hexdigest()
    return int(digest[:8], 16)


def assign_phase2(table: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_phase2_config()
    split_cfg = config["split"]
    fractions = split_cfg["fractions_of_development"]
    waves = int(split_cfg["replay_waves"])
    seed = int(config["seed"])

    frame = table[["patient_id", "source", "ever_septic", "n_hours", "split"]].copy()
    frame["p2_cohort"] = None
    frame.loc[frame["split"] == HOLDOUT, "p2_cohort"] = HOLDOUT

    names = [TRAIN, CALIBRATION, PROMOTION, "replay"]
    weights = np.array([float(fractions[n]) for n in names])
    weights = weights / weights.sum()
    development = frame[frame["split"] != HOLDOUT]
    for stratum, group in development.groupby(["source", "ever_septic"], sort=True):
        rng = np.random.default_rng(_stratum_seed(seed, stratum))
        ids = np.array(sorted(group["patient_id"].astype(str)))
        rng.shuffle(ids)
        bounds = np.round(np.cumsum(weights) * len(ids)).astype(int)
        start = 0
        for name, stop in zip(names, bounds):
            chunk = ids[start:stop]
            if name == "replay":
                for wave in range(waves):
                    frame.loc[frame["patient_id"].isin(chunk[wave::waves]), "p2_cohort"] = f"replay_w{wave + 1}"
            else:
                frame.loc[frame["patient_id"].isin(chunk), "p2_cohort"] = name
            start = stop
    if frame["p2_cohort"].isna().any():
        raise RuntimeError("Some patients were left unassigned")
    return frame.sort_values("patient_id").reset_index(drop=True)


def assignment_hash(frame: pd.DataFrame) -> str:
    lines = "\n".join(f"{p},{c}" for p, c in zip(frame["patient_id"], frame["p2_cohort"]))
    return sha256_text(lines)


def summarise(frame: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cohort, group in frame.groupby("p2_cohort", sort=True):
        out[cohort] = {
            "patients": int(len(group)),
            "patient_hours": int(group["n_hours"].sum()),
            "septic_patients": int(group["ever_septic"].sum()),
            "septic_patient_rate": round(float(group["ever_septic"].mean()), 5),
            "by_source": {str(k): int(v) for k, v in group["source"].value_counts().sort_index().items()},
        }
    return out


def build_and_write() -> dict[str, Any]:
    config = load_phase2_config()
    table = _holdout_table()
    frame = assign_phase2(table, config)
    # The inherited hold-out must be exactly holdout_v1's.
    if set(frame.loc[frame["p2_cohort"] == HOLDOUT, "patient_id"]) != set(table.loc[table["split"] == HOLDOUT, "patient_id"]):
        raise RuntimeError("Phase 2 hold-out differs from holdout_v1")
    version = config["split"]["version"]
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    frame[["patient_id", "source", "ever_septic", "n_hours", "p2_cohort"]].to_csv(
        SPLIT_DIR / f"{version}_patients.csv", index=False)
    metadata = {
        "split_version": version,
        "dataset_version": config["dataset_version"],
        "seed": int(config["seed"]),
        "parent_split": "holdout_v1",
        "strata": ["source", "ever_septic"],
        "fractions_of_development": config["split"]["fractions_of_development"],
        "assignment_sha256": assignment_hash(frame),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cohorts": summarise(frame),
    }
    write_json(SPLIT_DIR / f"{version}.json", metadata)
    return metadata


def load_phase2_split() -> tuple[pd.DataFrame, dict[str, Any]]:
    version = load_phase2_config()["split"]["version"]
    path = SPLIT_DIR / f"{version}_patients.csv"
    if not path.is_file():
        build_and_write()
    frame = pd.read_csv(path, dtype={"patient_id": str})
    metadata = read_json(SPLIT_DIR / f"{version}.json")
    if assignment_hash(frame) != metadata["assignment_sha256"]:
        raise RuntimeError("Phase 2 split file does not match its recorded SHA-256")
    return frame, metadata


def cohort_ids(frame: pd.DataFrame, *cohorts: str) -> list[str]:
    return sorted(frame.loc[frame["p2_cohort"].isin(cohorts), "patient_id"].astype(str))


def deterministic_subsample(ids: list[str], n: int, seed: int, salt: str) -> list[str]:
    """Patient-level, order-independent subsample (sorted ids, seeded permutation)."""
    ids = sorted(ids)
    if n >= len(ids):
        return ids
    rng = np.random.default_rng(_stratum_seed(seed, (salt,)))
    return sorted(rng.choice(np.array(ids), size=n, replace=False).tolist())
