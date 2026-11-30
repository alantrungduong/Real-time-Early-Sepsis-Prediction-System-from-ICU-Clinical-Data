"""Model-agnostic serving contract shared by training, batch, streaming and the dashboard.

A *bundle* is a directory:

    model.joblib          fitted estimator (sklearn / xgboost / lightgbm / catboost)
    preprocessor.json     FittedPreprocessor (imputation, log, fill, z-score)
    feature_config.json   feature engineering parameters (window, lags, lookback)
    feature_schema.json   the 415 feature names, in model order
    threshold.json        decision threshold chosen on the calibration cohort
    bundle_meta.json      algorithm, snapshot, schema hash, versions

Every consumer goes through :class:`SepsisModel`, so the probability and the
``>=`` threshold rule are computed identically everywhere. A legacy Phase 1
XGBoost directory (``model.json``) loads through the same class.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class ModelContractError(ValueError):
    """The bundle's feature contract does not match the expected one."""


def _read(path: Path, name: str) -> Any:
    return json.loads((path / name).read_text(encoding="utf-8"))


@dataclass
class SepsisModel:
    algorithm: str
    estimator: Any
    threshold: float
    feature_names: list[str]
    preprocessor: dict
    feature_config: dict
    meta: dict = field(default_factory=dict)
    version: str = "unversioned"

    # ------------------------------------------------------------- loading
    @classmethod
    def from_dir(cls, path: str | Path, version: str | None = None) -> "SepsisModel":
        root = Path(path)
        names = _read(root, "feature_schema.json")["columns"]
        threshold = float(_read(root, "threshold.json")["threshold"])
        preprocessor = _read(root, "preprocessor.json")
        config = _read(root, "feature_config.json")
        if "features" not in config:
            config = {"features": config, "preprocessing": {"impute_columns": ["HR", "O2Sat", "Temp"]}}
        if (root / "model.joblib").is_file():
            import joblib

            meta = _read(root, "bundle_meta.json") if (root / "bundle_meta.json").is_file() else {}
            estimator = joblib.load(root / "model.joblib")
            algorithm = meta.get("algorithm", type(estimator).__name__)
        elif (root / "model.json").is_file():  # Phase 1 frozen XGBoost booster
            import xgboost as xgb

            estimator = xgb.Booster()
            estimator.load_model(str(root / "model.json"))
            estimator.set_param({"nthread": 1})
            meta = {"algorithm": "xgboost_booster_phase1", "framework": "xgboost"}
            algorithm = meta["algorithm"]
        else:
            raise FileNotFoundError(f"No model.joblib or model.json under {root}")
        model = cls(algorithm, estimator, threshold, list(names), preprocessor, config, meta,
                    version or meta.get("version", root.name))
        model.validate_contract()
        return model

    @classmethod
    def from_bytes(cls, payload: bytes, version: str | None = None) -> "SepsisModel":
        """Rebuild from :meth:`to_bytes` (used to broadcast a bundle to executors)."""
        target = Path(tempfile.mkdtemp(prefix="sepsis_bundle_"))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(target)
        try:
            return cls.from_dir(target, version)
        finally:
            shutil.rmtree(target, ignore_errors=True)

    @staticmethod
    def _bundle_files(path: str | Path) -> list[Path]:
        """The files that make up a bundle (top-level files, sorted by name)."""
        return sorted((f for f in Path(path).iterdir() if f.is_file()), key=lambda f: f.name)

    @staticmethod
    def dir_to_bytes(path: str | Path) -> bytes:
        """Zip the bundle for broadcasting. Deterministic: fixed entry order, fixed
        timestamp and permissions, so the same files always give the same bytes."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in SepsisModel._bundle_files(path):
                info = zipfile.ZipInfo(file.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, file.read_bytes())
        return buffer.getvalue()

    @staticmethod
    def content_sha256(path: str | Path) -> str:
        """Identity of a bundle from its file names and contents only.

        Independent of download time, file mtimes and ZIP encoding, so the same
        registered version always has the same hash wherever it is downloaded.
        """
        digest = hashlib.sha256()
        for file in SepsisModel._bundle_files(path):
            data = file.read_bytes()
            name = file.name.encode("utf-8")
            digest.update(len(name).to_bytes(8, "big") + name + len(data).to_bytes(8, "big") + data)
        return digest.hexdigest()

    # ------------------------------------------------------------- contract
    def validate_contract(self, expected: list[str] | None = None) -> None:
        from src.bigdata.schema import lookback_feature_names

        columns = self.preprocessor["feature_columns"]
        derived = lookback_feature_names(columns, int(self.feature_config["features"]["lookback_hours"]))
        if derived != self.feature_names:
            raise ModelContractError("feature_schema.json does not match the preprocessor's lookback order")
        if expected is not None and list(expected) != self.feature_names:
            raise ModelContractError("Model feature order differs from the expected contract")
        if not 0.0 < self.threshold < 1.0:
            raise ModelContractError(f"Threshold {self.threshold} is not a probability")

    @property
    def fitted(self):
        from src.pipelines.processing.preprocessor import FittedPreprocessor

        return FittedPreprocessor.from_dict(self.preprocessor)

    # ------------------------------------------------------------- inference
    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        """Positive-class probability as float32, for a ``rows x 415`` float32 matrix."""
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ModelContractError(f"Expected (n, {len(self.feature_names)}) matrix, got {matrix.shape}")
        if matrix.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        estimator = self.estimator
        if type(estimator).__name__ == "Booster":
            import xgboost as xgb

            from src.shared.math import sigmoid

            margins = estimator.predict(xgb.DMatrix(matrix, feature_names=self.feature_names), output_margin=True)
            probabilities = sigmoid(margins)
        else:
            probabilities = estimator.predict_proba(matrix)[:, 1]
        probabilities = np.asarray(probabilities, dtype=np.float32)
        if not np.all(np.isfinite(probabilities)) or probabilities.min() < 0 or probabilities.max() > 1:
            raise ModelContractError("Model produced a non-probability output")
        return probabilities

    def decide(self, probabilities: np.ndarray) -> np.ndarray:
        return (np.asarray(probabilities, dtype=np.float32) >= np.float32(self.threshold)).astype(np.int32)

    def describe(self) -> dict[str, Any]:
        return {"algorithm": self.algorithm, "version": self.version, "threshold": self.threshold,
                "n_features": len(self.feature_names), **{k: v for k, v in self.meta.items() if k != "algorithm"}}


def write_bundle(directory: Path, estimator: Any, preprocessor_dir: Path, threshold: float,
                 meta: dict[str, Any]) -> Path:
    import joblib

    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, directory / "model.joblib", compress=3)
    for name in ("preprocessor.json", "feature_config.json", "feature_schema.json"):
        shutil.copyfile(preprocessor_dir / name, directory / name)
    (directory / "threshold.json").write_text(json.dumps({"threshold": float(threshold)}), encoding="utf-8")
    (directory / "bundle_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return directory
