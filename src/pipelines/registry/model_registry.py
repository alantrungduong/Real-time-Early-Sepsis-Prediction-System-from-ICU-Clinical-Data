from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipelines.config import PROJECT_ROOT


REQUIRED_ARTIFACTS = {
    "model.json",
    "preprocessor.json",
    "feature_config.json",
    "feature_schema.json",
    "threshold.json",
    "metrics.json",
    "cv_results.json",
    "utility_config.json",
    "metadata.json",
}


def _manifest_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        # Outside the project root (e.g. a temp dir on another drive). Keep POSIX
        # separators so the manifest stays readable on every platform.
        return resolved.as_posix()


def _validate_artifacts(path: Path) -> None:
    missing = sorted(name for name in REQUIRED_ARTIFACTS if not (path / name).is_file())
    if missing:
        raise FileNotFoundError(f"Candidate model is missing artifacts: {missing}")
    json.loads((path / "feature_schema.json").read_text(encoding="utf-8"))
    json.loads((path / "threshold.json").read_text(encoding="utf-8"))


def register_model(candidate_dir: str | Path, model_root: str | Path, model_version: str) -> Path:
    candidate = Path(candidate_dir)
    root = Path(model_root)
    root.mkdir(parents=True, exist_ok=True)
    _validate_artifacts(candidate)
    temporary = root / f"{model_version}.tmp"
    final = root / model_version
    if temporary.exists() or final.exists():
        raise FileExistsError(f"Model version already exists: {model_version}")
    shutil.copytree(candidate, temporary)
    _validate_artifacts(temporary)
    temporary.replace(final)
    return final


def promote_model(
    model_dir: str | Path,
    current_model_file: str | Path,
    dataset_version: str,
    threshold: float,
    pipeline: str = "team_v1",
) -> Path:
    model_path = Path(model_dir)
    _validate_artifacts(model_path)
    pointer = Path(current_model_file)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_version": model_path.name,
        "dataset_version": dataset_version,
        "model_path": _manifest_path(model_path / "model.json"),
        "preprocessor_path": _manifest_path(model_path / "preprocessor.json"),
        "feature_config_path": _manifest_path(model_path / "feature_config.json"),
        "pipeline": pipeline,
        "model_format": "xgboost_json",
        "threshold": float(threshold),
        "status": "current",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = pointer.with_suffix(pointer.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, pointer)
    return pointer


def read_current_model(current_model_file: str | Path) -> dict[str, Any] | None:
    """Return the active model manifest, or ``None`` when none is set yet."""
    pointer = Path(current_model_file)
    if not pointer.is_file():
        return None
    try:
        return json.loads(pointer.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_model_metrics(model_root: str | Path, model_version: str | None) -> dict[str, Any]:
    """Return a registered model's held-out metrics, or ``{}`` when unavailable.

    The bootstrap model is registered without a ``metrics.json``, so an empty
    dict legitimately means "no comparable metrics", not "an error occurred".
    """
    if not model_version:
        return {}
    metrics_path = Path(model_root) / model_version / "metrics.json"
    if not metrics_path.is_file():
        return {}
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return metrics if isinstance(metrics, dict) else {}


def load_champion(current_model_file: str | Path, model_root: str | Path) -> dict[str, Any]:
    """Return the active model's version and metrics for gate comparison."""
    manifest = read_current_model(current_model_file) or {}
    model_version = manifest.get("model_version")
    return {
        "model_version": model_version,
        "pipeline": manifest.get("pipeline"),
        "metrics": read_model_metrics(model_root, model_version),
    }


def list_model_versions(model_root: str | Path) -> list[str]:
    """Return every registered model version directory name, sorted."""
    root = Path(model_root)
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.endswith(".tmp")
    )


def rollback_model(
    model_root: str | Path,
    current_model_file: str | Path,
    target_version: str,
    history_file: str | Path | None = None,
) -> dict[str, Any]:
    """Point the active manifest back at an already registered model version.

    Only a complete, previously registered version is accepted. Nothing is
    deleted: the model being rolled away from stays on disk and can be promoted
    again. The pointer swap reuses :func:`promote_model`, so it is atomic.
    """

    root = Path(model_root)
    target = root / target_version
    if not target.is_dir():
        available = list_model_versions(root)
        raise FileNotFoundError(
            f"Cannot roll back to unregistered model version {target_version!r}; "
            f"available: {available}"
        )
    _validate_artifacts(target)

    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    threshold = float(json.loads((target / "threshold.json").read_text(encoding="utf-8"))["threshold"])

    previous = read_current_model(current_model_file) or {}
    previous_version = previous.get("model_version")

    pointer = promote_model(
        target,
        current_model_file,
        metadata.get("dataset_version", ""),
        threshold,
        pipeline=metadata.get("pipeline", "team_v1"),
    )

    record = {
        "action": "rollback",
        "previous_version": previous_version,
        "new_version": target_version,
        "threshold": threshold,
        "pipeline": metadata.get("pipeline", "team_v1"),
        "dataset_version": metadata.get("dataset_version", ""),
        "current_model_file": str(pointer),
        "changed": previous_version != target_version,
        "status": "success",
    }

    if history_file is not None:
        from src.pipelines.observability.retraining_logger import write_retraining_log

        write_retraining_log(record, history_file)

    return record
