from __future__ import annotations

import pytest

from src.pipelines.config import load_config
from src.pipelines.validation.performance_gate import (
    DEFAULT_MAX_AUPRC_DROP,
    DEFAULT_MAX_UTILITY_DROP,
    evaluate_performance_gate,
    gate_settings,
)


CONFIG = {"performance_gate": {"max_auprc_drop": 0.005, "max_utility_drop": 0.01}}


def test_performance_gate_accepts_candidate_within_tolerance() -> None:
    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    candidate = {"Full": {"AUPRC": 0.396, "Utility": 0.491}}
    assert evaluate_performance_gate(candidate, current, CONFIG) == {"passed": True, "reasons": []}


def test_performance_gate_explains_regression() -> None:
    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    candidate = {"Full": {"AUPRC": 0.39, "Utility": 0.48}}
    result = evaluate_performance_gate(candidate, current, CONFIG)
    assert result["passed"] is False
    assert len(result["reasons"]) == 2


def test_performance_gate_passes_when_no_champion_metrics_exist() -> None:
    """Bootstrap: the first team_v1 model has nothing to regress against."""
    candidate = {"Full": {"AUPRC": 0.30, "Utility": 0.20}}
    assert evaluate_performance_gate(candidate, {}, CONFIG)["passed"] is True
    assert evaluate_performance_gate(candidate, None, CONFIG)["passed"] is True


def test_performance_gate_rejects_a_candidate_without_metrics() -> None:
    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    result = evaluate_performance_gate({}, current, CONFIG)
    assert result["passed"] is False
    assert result["reasons"] == ["Candidate has no evaluation metrics"]


def test_performance_gate_flags_a_scope_missing_from_the_candidate() -> None:
    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    result = evaluate_performance_gate({"Other": {"AUPRC": 0.9}}, current, CONFIG)
    assert result["passed"] is False
    assert result["reasons"] == ["Missing metrics for scope Full"]


def test_performance_gate_works_against_the_real_project_config() -> None:
    """The shipped config must actually drive the gate, not raise KeyError."""
    config = load_config()
    assert "performance_gate" in config

    settings = gate_settings(config)
    assert settings["max_auprc_drop"] == pytest.approx(0.005)
    assert settings["max_utility_drop"] == pytest.approx(0.01)
    assert settings["scopes"] == ("Full",)

    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    regressed = {"Full": {"AUPRC": 0.20, "Utility": 0.10}}
    assert evaluate_performance_gate(regressed, current, config)["passed"] is False
    assert evaluate_performance_gate(current, current, config)["passed"] is True


def test_performance_gate_falls_back_to_documented_defaults() -> None:
    """A config without the section still gates, using project defaults."""
    settings = gate_settings({})
    assert settings["max_auprc_drop"] == pytest.approx(DEFAULT_MAX_AUPRC_DROP)
    assert settings["max_utility_drop"] == pytest.approx(DEFAULT_MAX_UTILITY_DROP)

    current = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}
    regressed = {"Full": {"AUPRC": 0.10, "Utility": 0.10}}
    assert evaluate_performance_gate(regressed, current, {})["passed"] is False

