"""Training/inference parity for the `team_v1` pipeline.

These compare the actual model input vectors, not just the resulting
predictions: same patient history plus same artifact must produce the same 415
numbers on both paths. Today both call `build_model_matrix`, so parity is
structural — these tests exist to keep it that way once a second (Spark or
streaming) feature implementation appears.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import xgboost as xgb

from src.inference.loader import ModelLoader
from src.inference.pipelines.team_v1 import INFERENCE_PATIENT_ID, TeamV1Pipeline
from src.pipelines.config import load_config, load_schema
from src.pipelines.processing.feature_builder import canonicalize_patient_frame
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import FittedPreprocessor
from src.pipelines.registry.model_registry import promote_model, register_model
from src.pipelines.training.evaluator import evaluate_model
from src.pipelines.training.trainer import train_final_model
from src.shared.math import sigmoid

CV_RESULT = {
    "params": {"max_depth": 2, "eta": 0.3, "tree_method": "hist", "seed": 42},
    "mean_best_iteration": 3,
    "best_threshold": 0.5,
    "log_columns": [],
}


@pytest.fixture
def trained_artifact(tmp_path, multi_patient_frame):
    """Train a real team_v1 model and promote it into a temporary registry."""
    config = load_config()
    schema = load_schema()
    candidate = tmp_path / "candidate"

    trained = train_final_model(
        multi_patient_frame, config, schema, CV_RESULT, candidate, "dataset_parity"
    )
    evaluate_model(candidate, multi_patient_frame, config, schema)
    registered = register_model(candidate, tmp_path / "models", "model_parity")
    manifest = promote_model(
        registered, tmp_path / "current_model.json", "dataset_parity", trained["threshold"]
    )
    return {
        "config": config,
        "schema": schema,
        "manifest": manifest,
        "model_dir": registered,
        "frame": multi_patient_frame,
    }


def _inference_config(feature_config: dict) -> dict:
    """Mirror how TeamV1Pipeline interprets a stored feature_config.json."""
    if "features" in feature_config:
        return feature_config
    return {
        "features": feature_config,
        "preprocessing": {"impute_columns": ["HR", "O2Sat", "Temp"]},
    }


def test_training_and_inference_build_identical_feature_vectors(trained_artifact) -> None:
    artifact = ModelLoader(trained_artifact["manifest"]).get_artifact()
    fitted = FittedPreprocessor.from_dict(artifact.preprocessor)
    inference_config = _inference_config(artifact.feature_config)

    frame = trained_artifact["frame"]
    canonical = canonicalize_patient_frame(frame)

    # Training path: the whole cohort in one matrix.
    training = build_model_matrix(canonical, fitted, trained_artifact["config"])

    for patient_id in canonical["patient_id"].unique():
        # Inference path: one patient, relabelled exactly as TeamV1Pipeline does.
        single = canonical[canonical["patient_id"] == patient_id].copy()
        single["patient_id"] = INFERENCE_PATIENT_ID
        inference = build_model_matrix(single, fitted, inference_config)

        mask = (training.keys["patient_id"] == patient_id).to_numpy()
        assert inference.feature_names == training.feature_names
        np.testing.assert_allclose(
            inference.matrix,
            training.matrix[mask],
            rtol=0,
            atol=0,
            err_msg=f"feature vectors diverge between training and inference for {patient_id}",
        )


def test_feature_schema_matches_the_stored_artifact(trained_artifact) -> None:
    artifact = ModelLoader(trained_artifact["manifest"]).get_artifact()
    fitted = FittedPreprocessor.from_dict(artifact.preprocessor)
    built = build_model_matrix(
        trained_artifact["frame"], fitted, trained_artifact["config"]
    )

    stored = json.loads(
        (trained_artifact["model_dir"] / "feature_schema.json").read_text(encoding="utf-8")
    )
    assert built.feature_names == stored["columns"]
    assert len(built.feature_names) == stored["n_features"]
    assert artifact.model.num_features() == stored["n_features"]


def test_inference_scores_match_scoring_the_training_matrix(trained_artifact) -> None:
    """Close the loop: the same row must get the same score on both paths."""
    artifact = ModelLoader(trained_artifact["manifest"]).get_artifact()
    fitted = FittedPreprocessor.from_dict(artifact.preprocessor)
    canonical = canonicalize_patient_frame(trained_artifact["frame"])
    training = build_model_matrix(canonical, fitted, trained_artifact["config"])

    margins = artifact.model.predict(
        xgb.DMatrix(training.matrix, feature_names=training.feature_names),
        output_margin=True,
    )
    expected = sigmoid(margins)

    for patient_id in canonical["patient_id"].unique():
        single = canonical[canonical["patient_id"] == patient_id].drop(
            columns=["patient_id", "source"]
        )
        results = TeamV1Pipeline().predict_patient(single, artifact)

        mask = (training.keys["patient_id"] == patient_id).to_numpy()
        np.testing.assert_allclose(results["risk_score"].to_numpy(), expected[mask], atol=1e-6)
        np.testing.assert_array_equal(
            results["ICULOS"].to_numpy(),
            training.keys.loc[mask, "ICULOS"].astype(int).to_numpy(),
        )


def test_inference_is_independent_of_input_row_order(trained_artifact) -> None:
    """Shuffling an uploaded patient file must not change its scores."""
    artifact = ModelLoader(trained_artifact["manifest"]).get_artifact()
    canonical = canonicalize_patient_frame(trained_artifact["frame"])
    single = canonical[canonical["patient_id"] == "p000001"].drop(
        columns=["patient_id", "source"]
    )

    ordered = TeamV1Pipeline().predict_patient(single, artifact)

    rng = np.random.default_rng(11)
    shuffled_input = single.iloc[rng.permutation(len(single))].reset_index(drop=True)
    shuffled = TeamV1Pipeline().predict_patient(shuffled_input, artifact)

    np.testing.assert_array_equal(ordered["ICULOS"].to_numpy(), shuffled["ICULOS"].to_numpy())
    np.testing.assert_allclose(
        ordered["risk_score"].to_numpy(), shuffled["risk_score"].to_numpy()
    )


def test_inference_reports_raw_iculos_not_the_standardized_feature(trained_artifact) -> None:
    """ICULOS is both a row key and a model feature; output must use the key."""
    artifact = ModelLoader(trained_artifact["manifest"]).get_artifact()
    canonical = canonicalize_patient_frame(trained_artifact["frame"])
    single = canonical[canonical["patient_id"] == "p000002"].drop(
        columns=["patient_id", "source"]
    )

    results = TeamV1Pipeline().predict_patient(single, artifact)

    np.testing.assert_array_equal(
        results["ICULOS"].to_numpy(), single["ICULOS"].astype(int).to_numpy()
    )
