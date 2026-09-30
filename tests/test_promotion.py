"""Promotion safety: registration preserves a challenger, the gate decides serving.

The pre-Phase-0 DAG promoted every candidate that trained successfully. These
tests pin the guarded behaviour: a regressed challenger stays registered but
never replaces the active model.
"""

from __future__ import annotations

import json

import pytest

from src.pipelines.config import load_config
from src.pipelines.registry.model_registry import (
    REQUIRED_ARTIFACTS,
    read_current_model,
    register_model,
)
from src.pipelines.registry.promotion import decide_promotion, promote_if_gate_passes

CHAMPION_METRICS = {"Full": {"AUPRC": 0.40, "Utility": 0.50}}


def _candidate(tmp_path, name: str, *, threshold: float, metrics: dict):
    directory = tmp_path / f"candidate_{name}"
    directory.mkdir()
    payloads = {
        "metadata.json": {"dataset_version": f"dataset_{name}", "pipeline": "team_v1"},
        "threshold.json": {"threshold": threshold},
        "metrics.json": metrics,
    }
    for artifact in REQUIRED_ARTIFACTS:
        (directory / artifact).write_text(
            json.dumps(payloads.get(artifact, {})), encoding="utf-8"
        )
    return directory


@pytest.fixture
def registry(tmp_path):
    model_root = tmp_path / "models"
    pointer = tmp_path / "current_model.json"
    champion_dir = _candidate(tmp_path, "champ", threshold=0.4, metrics=CHAMPION_METRICS)
    registered = register_model(champion_dir, model_root, "model_champion")
    promote_if_gate_passes(
        registered_dir=registered,
        candidate_model="model_champion",
        candidate_metrics=CHAMPION_METRICS,
        dataset_version="dataset_champ",
        threshold=0.4,
        model_root=model_root,
        current_model_file=pointer,
        config=load_config(),
    )
    return {"model_root": model_root, "pointer": pointer, "tmp_path": tmp_path}


def test_first_model_is_promoted_when_no_champion_exists(tmp_path) -> None:
    model_root = tmp_path / "models"
    pointer = tmp_path / "current_model.json"
    registered = register_model(
        _candidate(tmp_path, "first", threshold=0.3, metrics={"Full": {"AUPRC": 0.1, "Utility": 0.1}}),
        model_root,
        "model_first",
    )

    record = promote_if_gate_passes(
        registered_dir=registered,
        candidate_model="model_first",
        candidate_metrics={"Full": {"AUPRC": 0.1, "Utility": 0.1}},
        dataset_version="dataset_first",
        threshold=0.3,
        model_root=model_root,
        current_model_file=pointer,
        config=load_config(),
    )

    assert record["status"] == "success"
    assert record["compared_against_champion_metrics"] is False
    assert read_current_model(pointer)["model_version"] == "model_first"


def test_regressed_challenger_is_registered_but_not_promoted(registry) -> None:
    regressed = {"Full": {"AUPRC": 0.10, "Utility": 0.10}}
    registered = register_model(
        _candidate(registry["tmp_path"], "bad", threshold=0.7, metrics=regressed),
        registry["model_root"],
        "model_regressed",
    )

    record = promote_if_gate_passes(
        registered_dir=registered,
        candidate_model="model_regressed",
        candidate_metrics=regressed,
        dataset_version="dataset_bad",
        threshold=0.7,
        model_root=registry["model_root"],
        current_model_file=registry["pointer"],
        config=load_config(),
    )

    assert record["status"] == "rejected"
    assert record["gate_passed"] is False
    assert record["gate_reasons"]
    assert record["current_model_after"] == "model_champion"

    # The champion still serves ...
    assert read_current_model(registry["pointer"])["model_version"] == "model_champion"
    # ... and the rejected challenger is preserved for review, not deleted.
    rejected_dir = registry["model_root"] / "model_regressed"
    assert rejected_dir.is_dir()
    assert (rejected_dir / "metrics.json").is_file()
    assert json.loads((rejected_dir / "metrics.json").read_text(encoding="utf-8")) == regressed


def test_improved_challenger_is_promoted(registry) -> None:
    improved = {"Full": {"AUPRC": 0.55, "Utility": 0.60}}
    registered = register_model(
        _candidate(registry["tmp_path"], "good", threshold=0.45, metrics=improved),
        registry["model_root"],
        "model_improved",
    )

    record = promote_if_gate_passes(
        registered_dir=registered,
        candidate_model="model_improved",
        candidate_metrics=improved,
        dataset_version="dataset_good",
        threshold=0.45,
        model_root=registry["model_root"],
        current_model_file=registry["pointer"],
        config=load_config(),
    )

    assert record["status"] == "success"
    assert record["champion_before"] == "model_champion"
    manifest = read_current_model(registry["pointer"])
    assert manifest["model_version"] == "model_improved"
    assert manifest["threshold"] == pytest.approx(0.45)


def test_challenger_within_tolerance_is_promoted(registry) -> None:
    """A tiny, expected fluctuation must not block a retrain."""
    within = {"Full": {"AUPRC": 0.397, "Utility": 0.493}}
    registered = register_model(
        _candidate(registry["tmp_path"], "near", threshold=0.41, metrics=within),
        registry["model_root"],
        "model_near",
    )

    record = promote_if_gate_passes(
        registered_dir=registered,
        candidate_model="model_near",
        candidate_metrics=within,
        dataset_version="dataset_near",
        threshold=0.41,
        model_root=registry["model_root"],
        current_model_file=registry["pointer"],
        config=load_config(),
    )

    assert record["status"] == "success"


def test_decide_promotion_does_not_touch_the_pointer(registry) -> None:
    regressed = {"Full": {"AUPRC": 0.01, "Utility": 0.01}}
    before = read_current_model(registry["pointer"])

    decision = decide_promotion(
        regressed, registry["model_root"], registry["pointer"], load_config()
    )

    assert decision["gate_passed"] is False
    assert decision["champion_before"] == "model_champion"
    assert read_current_model(registry["pointer"]) == before
