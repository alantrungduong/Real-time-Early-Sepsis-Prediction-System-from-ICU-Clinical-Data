"""Champion-vs-challenger gate guarding model promotion.

The tolerances are PROJECT ENGINEERING DEFAULTS, not clinical acceptance
criteria. They answer "did this retrain regress against what is already
serving?", and they are deliberately tight because a retrain on a comparable
cohort should not move held-out AUPRC or utility much. Override them in
``configs/retraining.yaml`` under ``performance_gate``.

A clinically meaningful acceptance bar would have to be set against a frozen,
versioned hold-out cohort and agreed with clinicians; see
``docs/BASELINE_BEFORE_BIGDATA.md`` for why that does not exist yet.
"""

from __future__ import annotations

from typing import Any


#: Maximum tolerated drop in held-out AUPRC versus the active model.
DEFAULT_MAX_AUPRC_DROP = 0.005
#: Maximum tolerated drop in held-out normalized utility versus the active model.
DEFAULT_MAX_UTILITY_DROP = 0.01
#: Metric scopes compared. Only "Full" exists today because `classify_source`
#: assigns every patient to a single cohort.
DEFAULT_SCOPES = ("Full",)


def gate_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve gate tolerances from config, falling back to project defaults."""
    gate = config.get("performance_gate") or {}
    return {
        "max_auprc_drop": float(gate.get("max_auprc_drop", DEFAULT_MAX_AUPRC_DROP)),
        "max_utility_drop": float(gate.get("max_utility_drop", DEFAULT_MAX_UTILITY_DROP)),
        "scopes": tuple(gate.get("scopes") or DEFAULT_SCOPES),
    }


def evaluate_performance_gate(
    candidate: dict[str, Any],
    current: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Decide whether ``candidate`` may replace ``current``.

    Returns ``{"passed": bool, "reasons": list[str]}``. An empty ``current``
    means nothing comparable is serving yet (bootstrap), which passes — there is
    no champion to regress against.
    """

    settings = gate_settings(config)
    max_auprc_drop = settings["max_auprc_drop"]
    max_utility_drop = settings["max_utility_drop"]

    if not candidate:
        return {"passed": False, "reasons": ["Candidate has no evaluation metrics"]}

    if not current:
        # Bootstrap promotion: no champion metrics exist to compare against.
        return {"passed": True, "reasons": []}

    reasons: list[str] = []
    for scope in settings["scopes"]:
        candidate_scope = candidate.get(scope, {})
        current_scope = current.get(scope, {})
        if not candidate_scope or not current_scope:
            reasons.append(f"Missing metrics for scope {scope}")
            continue
        if candidate_scope.get("AUPRC", float("-inf")) < current_scope.get("AUPRC", 0.0) - max_auprc_drop:
            reasons.append(f"{scope}: AUPRC drop exceeds {max_auprc_drop}")
        if candidate_scope.get("Utility", float("-inf")) < current_scope.get("Utility", 0.0) - max_utility_drop:
            reasons.append(f"{scope}: Utility drop exceeds {max_utility_drop}")
    return {"passed": not reasons, "reasons": reasons}
