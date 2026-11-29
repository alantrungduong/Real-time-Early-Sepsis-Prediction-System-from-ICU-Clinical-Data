"""The three model lineages in this repository, as the dashboard should describe them.

1. **Sepsyd v1** – the original third-party CinC 2019 model converted to
   XGBoost JSON; served by the single-patient "Patient prediction" page through
   ``artifacts/current_model.json``. Trained by its authors on the public
   Challenge training data; overlap with our hold-out cannot be excluded.
2. **reference_baseline_v1** – the Phase 1 frozen XGBoost (Pandas-trained),
   used by the Phase 1 Big Data batch/streaming pipeline.
3. **Phase 2 MLflow champion** – ``models:/sepsis_prediction_model@champion``;
   the version the streaming job actually serves is recorded in
   ``artifacts/phase2/deployed_model.json`` once it has been loaded and validated.

Everything here reads files only (MLflow is optional), so the dashboard never
blocks on an unavailable server.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.phase2.config import DEPLOYED_MODEL_FILE, REPORT_DIR, read_json
from src.shared.paths import ARTIFACTS_DIR, PROJECT_ROOT

REFERENCE_DIR = PROJECT_ROOT / "artifacts" / "models" / "reference_baseline_v1"


def sepsyd() -> dict[str, Any]:
    manifest = read_json(ARTIFACTS_DIR / "current_model.json", {}) or {}
    return {"lineage": "Sepsyd v1 (original CinC 2019 entry, converted)", "version": manifest.get("model_version"),
            "pipeline": manifest.get("pipeline"), "threshold": manifest.get("threshold"),
            "used_by": "Patient prediction / Unit watchlist pages"}


def reference_baseline() -> dict[str, Any]:
    threshold = read_json(REFERENCE_DIR / "threshold.json", {}) or {}
    return {"lineage": "Phase 1 frozen reference (XGBoost, Pandas-trained)", "version": "reference_baseline_v1",
            "threshold": threshold.get("threshold"), "used_by": "Phase 1 batch + streaming runs"}


def deployed() -> dict[str, Any] | None:
    """The model version the streaming job last loaded (None if never deployed)."""
    return read_json(DEPLOYED_MODEL_FILE)


def champion_selection() -> dict[str, Any] | None:
    return read_json(REPORT_DIR / "champion_selection.json")


def registry_aliases(timeout_s: float = 2.0) -> dict[str, Any]:
    """Live aliases from MLflow; returns {'error': ...} when the server is down."""
    import urllib.parse
    import urllib.request

    from src.phase2.config import load_phase2_config, tracking_uri

    name = load_phase2_config()["mlflow"]["registered_model"]
    url = f"{tracking_uri()}/api/2.0/mlflow/registered-models/get?name={urllib.parse.quote(name)}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            model = json.loads(response.read().decode("utf-8"))["registered_model"]
        return {a["alias"]: a["version"] for a in model.get("aliases", [])}
    except Exception as error:  # noqa: BLE001
        return {"error": str(error)}


def threshold_for(model_version: str | None) -> tuple[float, str]:
    """Decision threshold for the model that produced a streamed score."""
    info = deployed()
    if info and model_version and str(model_version) == str(info.get("model_version_label")):
        return float(info["threshold"]), f"{info['algorithm']} v{info['registered_version']} (MLflow champion)"
    ref = reference_baseline()
    return float(ref["threshold"]), "reference_baseline_v1 (Phase 1)"


def report(name: str) -> Any:
    return read_json(REPORT_DIR / name)


def reports_dir() -> Path:
    return REPORT_DIR
