"""Inference pipeline for models produced by the Airflow retraining DAG."""

from __future__ import annotations

import pandas as pd
import xgboost as xgb

from src.inference.loader import ModelArtifact
from src.inference.pipelines.base import PredictionPipeline
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import FittedPreprocessor
from src.shared.math import sigmoid

#: Inference receives one patient per call, so the patient key only has to be
#: stable within the call — it never leaves this function.
INFERENCE_PATIENT_ID = "inference_patient"


class TeamV1Pipeline(PredictionPipeline):
    def predict_patient(
        self,
        df: pd.DataFrame,
        artifact: ModelArtifact,
    ) -> pd.DataFrame:
        frame = df.copy()
        frame["patient_id"] = INFERENCE_PATIENT_ID
        frame["source"] = "all"

        fitted = FittedPreprocessor.from_dict(artifact.preprocessor)
        stored_config = artifact.feature_config
        if "features" in stored_config:
            inference_config = stored_config
        else:
            inference_config = {
                "features": stored_config,
                "preprocessing": {"impute_columns": ["HR", "O2Sat", "Temp"]},
            }

        # Same builder the trainer and evaluator use, so the feature vector for a
        # given patient-hour cannot drift between training and serving.
        built = build_model_matrix(frame, fitted, inference_config)

        if artifact.model.num_features() != len(built.feature_names):
            raise ValueError(
                "Inference feature count does not match model: "
                f"{len(built.feature_names)} != {artifact.model.num_features()}"
            )
        margins = artifact.model.predict(
            xgb.DMatrix(built.matrix, feature_names=built.feature_names),
            output_margin=True,
        )
        probabilities = sigmoid(margins)
        return pd.DataFrame(
            {
                "ICULOS": built.keys["ICULOS"].astype(int).to_numpy(),
                "risk_score": probabilities,
                "prediction": (probabilities >= artifact.threshold).astype(int),
            }
        )
