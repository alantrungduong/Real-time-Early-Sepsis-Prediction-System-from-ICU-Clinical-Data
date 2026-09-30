"""The promote-or-keep decision, kept out of the DAG so it can be tested.

Registration and promotion are deliberately separate: a challenger is always
registered under its own version, and only replaces the active model when it
clears the performance gate. A rejected challenger keeps its artifacts and its
metrics on disk so the decision can be reviewed and reversed by hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.pipelines.registry.model_registry import load_champion, promote_model
from src.pipelines.validation.performance_gate import evaluate_performance_gate


def decide_promotion(
    candidate_metrics: dict[str, Any],
    model_root: str | Path,
    current_model_file: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compare the challenger against the active model without changing anything."""
    champion = load_champion(current_model_file, model_root)
    gate = evaluate_performance_gate(candidate_metrics, champion["metrics"], config)
    return {
        "champion_before": champion["model_version"],
        "gate_passed": bool(gate["passed"]),
        "gate_reasons": list(gate["reasons"]),
        "compared_against_champion_metrics": bool(champion["metrics"]),
    }


def promote_if_gate_passes(
    registered_dir: str | Path,
    candidate_model: str,
    candidate_metrics: dict[str, Any],
    dataset_version: str,
    threshold: float,
    model_root: str | Path,
    current_model_file: str | Path,
    config: dict[str, Any],
    pipeline: str = "team_v1",
) -> dict[str, Any]:
    """Promote the challenger only if it clears the gate; otherwise keep the champion.

    Returns the decision record in both cases. ``status`` is ``"success"`` when
    the pointer moved and ``"rejected"`` when the champion was kept.
    """

    decision = decide_promotion(candidate_metrics, model_root, current_model_file, config)
    record: dict[str, Any] = {
        **decision,
        "candidate_model": candidate_model,
        "dataset_version": dataset_version,
        "registered_dir": str(registered_dir),
        "metrics": candidate_metrics,
    }

    if not decision["gate_passed"]:
        record.update(status="rejected", current_model_after=decision["champion_before"])
        return record

    pointer = promote_model(
        Path(registered_dir), current_model_file, dataset_version, threshold, pipeline=pipeline
    )
    record.update(
        status="success",
        current_model_after=candidate_model,
        current_model_file=str(pointer),
    )
    return record
