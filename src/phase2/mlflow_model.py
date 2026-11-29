"""MLflow pyfunc wrapper around a serving bundle (see ``src/phase2/serving.py``)."""

from __future__ import annotations

import mlflow.pyfunc
import numpy as np


class SepsisBundlePyfunc(mlflow.pyfunc.PythonModel):
    """``predict`` returns positive-class probabilities for a rows x 415 input."""

    def load_context(self, context):
        from src.phase2.serving import SepsisModel

        self.model = SepsisModel.from_dir(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        return self.model.predict_proba(np.asarray(model_input, dtype=np.float32))
