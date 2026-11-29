"""Read training/evaluation snapshots exported from HDFS Gold.

A snapshot part is Parquet with keys, optional ``SepsisLabel`` and
``features: list<float>[415]``. Rows are put in canonical
``(patient_id, ICULOS)`` order here, because the Clinical Utility metric is
computed per patient over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.phase2.config import SNAPSHOT_DIR, read_json

LABEL = "SepsisLabel"


@dataclass
class Part:
    keys: pd.DataFrame          # patient_id, ICULOS, source, p2_cohort[, SepsisLabel]
    X: np.ndarray               # float32, rows x 415

    @property
    def y(self) -> np.ndarray:
        return self.keys[LABEL].to_numpy(dtype=np.int32)

    @property
    def groups(self) -> np.ndarray:
        return self.keys["patient_id"].astype(str).to_numpy()

    def __len__(self) -> int:
        return len(self.keys)


def _features_to_matrix(table: pa.Table) -> np.ndarray:
    column = table.column("features").combine_chunks()
    width = len(column[0]) if len(column) else 415
    flat = pc.list_flatten(column).to_numpy(zero_copy_only=False)
    if flat.size != len(column) * width:
        raise ValueError("Ragged feature vectors in snapshot")
    return np.ascontiguousarray(flat.reshape(len(column), width), dtype=np.float32)


def read_part(path: Path, patient_ids: set[str] | None = None) -> Part:
    table = pq.read_table(path)
    if patient_ids is not None:
        table = table.filter(pc.is_in(table.column("patient_id"), value_set=pa.array(sorted(patient_ids))))
    order = pc.sort_indices(table, sort_keys=[("patient_id", "ascending"), ("ICULOS", "ascending")])
    table = table.take(order)
    keys = table.drop(["features"]).to_pandas()
    if keys.duplicated(["patient_id", "ICULOS"]).any():
        raise ValueError(f"Duplicate (patient_id, ICULOS) keys in {path}")
    return Part(keys, _features_to_matrix(table))


def concat(parts: list[Part]) -> Part:
    keys = pd.concat([p.keys for p in parts], ignore_index=True)
    X = np.concatenate([p.X for p in parts], axis=0)
    order = np.lexsort((keys["ICULOS"].to_numpy(), keys["patient_id"].astype(str).to_numpy()))
    keys, X = keys.iloc[order].reset_index(drop=True), X[order]
    if keys.duplicated(["patient_id", "ICULOS"]).any():
        raise ValueError("Duplicate patient-hours across concatenated snapshot parts")
    return Part(keys, X)


def snapshot_manifest(snapshot_id: str) -> dict:
    manifest = read_json(SNAPSHOT_DIR / snapshot_id / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"Snapshot {snapshot_id} has no manifest")
    return manifest


def load_split_part(snapshot_id: str, part: str) -> Part:
    return read_part(SNAPSHOT_DIR / snapshot_id / part)


def load_training_part(snapshot_id: str) -> Part:
    """The training data of a (possibly incremental) snapshot.

    An incremental snapshot lists its sources: the base train part plus the
    replay patients whose delayed labels became eligible.
    """
    manifest = snapshot_manifest(snapshot_id)
    sources = manifest.get("training_sources") or [{"snapshot": snapshot_id, "part": "train"}]
    return concat([load_split_part(s["snapshot"], s["part"]) for s in sources])
