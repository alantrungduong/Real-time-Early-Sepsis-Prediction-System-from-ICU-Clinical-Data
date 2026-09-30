"""Rollback of the active model pointer to a previously registered version."""

from __future__ import annotations

import json

import pytest

from src.pipelines.registry.model_registry import (
    REQUIRED_ARTIFACTS,
    list_model_versions,
    load_champion,
    read_current_model,
    register_model,
    rollback_model,
)


def _candidate(tmp_path, name: str, *, threshold: float, auprc: float, complete: bool = True):
    """Build a directory holding the artifacts a registered model must have."""
    directory = tmp_path / f"candidate_{name}"
    directory.mkdir()
    payloads = {
        "metadata.json": {
            "dataset_version": f"dataset_{name}",
            "pipeline": "team_v1",
            "model_format": "xgboost_json",
        },
        "threshold.json": {"threshold": threshold},
        "metrics.json": {"Full": {"AUPRC": auprc, "Utility": auprc / 2}},
    }
    for artifact in REQUIRED_ARTIFACTS:
        if not complete and artifact == "metrics.json":
            continue
        (directory / artifact).write_text(
            json.dumps(payloads.get(artifact, {})), encoding="utf-8"
        )
    return directory


@pytest.fixture
def registry(tmp_path):
    model_root = tmp_path / "models"
    pointer = tmp_path / "current_model.json"
    register_model(_candidate(tmp_path, "a", threshold=0.40, auprc=0.50), model_root, "model_a")
    register_model(_candidate(tmp_path, "b", threshold=0.65, auprc=0.30), model_root, "model_b")
    return {"model_root": model_root, "pointer": pointer, "tmp_path": tmp_path}


def test_rollback_switches_the_pointer_to_a_registered_version(registry) -> None:
    rollback_model(registry["model_root"], registry["pointer"], "model_a")
    record = rollback_model(registry["model_root"], registry["pointer"], "model_b")

    manifest = read_current_model(registry["pointer"])
    assert record["previous_version"] == "model_a"
    assert record["new_version"] == "model_b"
    assert record["changed"] is True
    assert manifest["model_version"] == "model_b"
    # Threshold and pipeline are read from the target's own artifacts.
    assert manifest["threshold"] == pytest.approx(0.65)
    assert manifest["pipeline"] == "team_v1"
    assert manifest["dataset_version"] == "dataset_b"


def test_rollback_keeps_every_registered_version_on_disk(registry) -> None:
    rollback_model(registry["model_root"], registry["pointer"], "model_b")
    rollback_model(registry["model_root"], registry["pointer"], "model_a")

    assert list_model_versions(registry["model_root"]) == ["model_a", "model_b"]
    for version in ("model_a", "model_b"):
        assert (registry["model_root"] / version / "model.json").is_file()


def test_rollback_to_unregistered_version_is_refused(registry) -> None:
    with pytest.raises(FileNotFoundError, match="unregistered model version"):
        rollback_model(registry["model_root"], registry["pointer"], "model_does_not_exist")


def test_rollback_refuses_an_incomplete_model(registry) -> None:
    incomplete = _candidate(registry["tmp_path"], "c", threshold=0.5, auprc=0.4, complete=False)
    target = registry["model_root"] / "model_incomplete"
    target.mkdir()
    for artifact in incomplete.iterdir():
        (target / artifact.name).write_bytes(artifact.read_bytes())

    with pytest.raises(FileNotFoundError, match="missing artifacts"):
        rollback_model(registry["model_root"], registry["pointer"], "model_incomplete")


def test_rollback_to_the_active_version_is_a_no_op_but_still_valid(registry) -> None:
    rollback_model(registry["model_root"], registry["pointer"], "model_a")
    record = rollback_model(registry["model_root"], registry["pointer"], "model_a")

    assert record["changed"] is False
    assert read_current_model(registry["pointer"])["model_version"] == "model_a"


def test_rollback_is_logged_when_a_history_file_is_given(registry) -> None:
    history = registry["tmp_path"] / "logs" / "retraining_history.jsonl"
    rollback_model(registry["model_root"], registry["pointer"], "model_a", history_file=history)
    rollback_model(registry["model_root"], registry["pointer"], "model_b", history_file=history)

    entries = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
    assert [entry["action"] for entry in entries] == ["rollback", "rollback"]
    assert entries[1]["previous_version"] == "model_a"
    assert entries[1]["new_version"] == "model_b"
    assert "logged_at" in entries[1]


def test_load_champion_reports_version_and_metrics(registry) -> None:
    rollback_model(registry["model_root"], registry["pointer"], "model_a")
    champion = load_champion(registry["pointer"], registry["model_root"])

    assert champion["model_version"] == "model_a"
    assert champion["metrics"]["Full"]["AUPRC"] == pytest.approx(0.50)


def test_load_champion_is_empty_when_nothing_is_promoted(tmp_path) -> None:
    champion = load_champion(tmp_path / "missing.json", tmp_path / "models")

    assert champion["model_version"] is None
    assert champion["metrics"] == {}
