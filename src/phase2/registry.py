"""Champion selection and the MLflow Model Registry.

Aliases on ``sepsis_prediction_model``:

* ``champion``           the registered model streaming should serve
* ``previous_champion``  the champion before the last promotion (rollback target)
* ``challenger``         the best candidate of the latest cycle that was NOT promoted

The *deployed* version is separate: ``artifacts/phase2/deployed_model.json`` is
written only by the streaming job after it has loaded and validated a version.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.phase2.config import ARTIFACT_DIR, load_phase2_config, tracking_uri

CHAMPION, PREVIOUS, CHALLENGER = "champion", "previous_champion", "challenger"


def _client():
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient(tracking_uri=tracking_uri())


def model_name() -> str:
    return load_phase2_config()["mlflow"]["registered_model"]


def eligibility(result: dict[str, Any], cfg: dict[str, Any] | None = None) -> list[str]:
    """Reasons a candidate is NOT eligible (empty list = eligible)."""
    policy = (cfg or load_phase2_config())["selection"]
    val = result["validation"]
    reasons = []
    if val["AUPRC"] < float(policy["min_auprc"]):
        reasons.append(f"AUPRC {val['AUPRC']:.4f} < {policy['min_auprc']}")
    if val["Utility"] <= float(policy["min_utility"]):
        reasons.append(f"Utility {val['Utility']:.4f} <= {policy['min_utility']}")
    if result["latency_ms_per_1k_rows"] > float(policy["max_latency_ms_per_1k_rows"]):
        reasons.append(f"latency {result['latency_ms_per_1k_rows']} ms/1k rows over budget")
    return reasons


def rank(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Primary: validation AUPRC; ties: Utility, then lower latency."""
    return sorted(results, key=lambda r: (-r["validation"]["AUPRC"], -r["validation"]["Utility"],
                                          r["latency_ms_per_1k_rows"]))


def select(results: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    table = []
    for r in rank(results):
        reasons = eligibility(r)
        table.append({"algorithm": r["algorithm"], "run_id": r["run_id"], "eligible": not reasons,
                      "reasons": reasons, "val_AUPRC": r["validation"]["AUPRC"],
                      "val_Utility": r["validation"]["Utility"], "latency_ms_per_1k_rows": r["latency_ms_per_1k_rows"]})
    winner = next((r for r in rank(results) if not eligibility(r)), None)
    return winner, table


def register(result: dict[str, Any], description: str) -> str:
    import mlflow

    client = _client()
    name = model_name()
    try:
        client.get_registered_model(name)
    except Exception:  # noqa: BLE001
        client.create_registered_model(name, description="Phase 2 sepsis early-warning model (415-feature contract)")
    existing = client.search_model_versions(f"name='{name}' and run_id='{result['run_id']}'")
    if existing:  # idempotent: one registered version per training run
        return str(existing[0].version)
    version = mlflow.register_model(f"runs:/{result['run_id']}/model", name).version
    tags = {"algorithm": result["algorithm"], "cycle_id": result["cycle_id"], "snapshot_id": result["snapshot_id"],
            "threshold": str(result["threshold"]), "val_AUPRC": f"{result['validation']['AUPRC']:.6f}",
            "val_Utility": f"{result['validation']['Utility']:.6f}", "feature_contract": "415 = 83 x 5 lookback"}
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)
    client.update_model_version(name, version, description=description)
    return str(version)


def alias_version(alias: str) -> str | None:
    try:
        return str(_client().get_model_version_by_alias(model_name(), alias).version)
    except Exception:  # noqa: BLE001
        return None


def set_champion(version: str) -> dict[str, Any]:
    client = _client()
    name = model_name()
    previous = alias_version(CHAMPION)
    if previous and previous != str(version):
        client.set_registered_model_alias(name, PREVIOUS, previous)
    client.set_registered_model_alias(name, CHAMPION, str(version))
    return {"champion": str(version), "previous_champion": previous,
            "at": datetime.now(timezone.utc).isoformat()}


def set_challenger(version: str) -> None:
    _client().set_registered_model_alias(model_name(), CHALLENGER, str(version))


def rollback() -> dict[str, Any]:
    """Point ``champion`` back at ``previous_champion`` (and swap the two)."""
    current, previous = alias_version(CHAMPION), alias_version(PREVIOUS)
    if not previous:
        raise RuntimeError("No previous_champion alias; nothing to roll back to")
    client = _client()
    client.set_registered_model_alias(model_name(), CHAMPION, previous)
    client.set_registered_model_alias(model_name(), PREVIOUS, current)
    return {"champion": previous, "previous_champion": current, "rolled_back_at": datetime.now(timezone.utc).isoformat()}


def version_info(version: str) -> dict[str, Any]:
    mv = _client().get_model_version(model_name(), str(version))
    return {"name": mv.name, "version": str(mv.version), "run_id": mv.run_id, "tags": dict(mv.tags),
            "source": mv.source, "aliases": list(getattr(mv, "aliases", []) or [])}


def download_bundle(alias_or_version: str, target: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve an alias to a CONCRETE version and download its serving bundle."""
    import mlflow

    version = alias_version(alias_or_version) if not str(alias_or_version).isdigit() else str(alias_or_version)
    if version is None:
        raise RuntimeError(f"Alias {alias_or_version!r} is not set on {model_name()}")
    info = version_info(version)
    target = target or ARTIFACT_DIR / "deployed" / f"v{version}"
    mlflow.set_tracking_uri(tracking_uri())
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{model_name()}/{version}",
                                                     dst_path=str(target)))
    bundle = next(p.parent for p in local.rglob("model.joblib"))
    return bundle, info
