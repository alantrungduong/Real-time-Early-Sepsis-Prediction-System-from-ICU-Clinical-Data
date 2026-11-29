"""One evaluation implementation for every algorithm.

* AUPRC = ``sklearn.metrics.average_precision_score`` (step-wise average
  precision over all patient-hours, positive class = SepsisLabel 1). It is not
  the trapezoidal area under the PR curve.
* AUROC = ``roc_auc_score`` over patient-hours.
* Precision / Recall / F1 / confusion matrix at the model's own threshold.
* Utility = normalized PhysioNet/CinC 2019 clinical utility
  (``src/pipelines/training/utility.py``: dt_early −12 h, dt_optimal −6 h,
  dt_late +3 h, FP −0.05, FN up to −2), computed per patient in ICULOS order.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.pipelines.training.evaluator import _metric_set
from src.pipelines.training.ml_adapter import group_patient_outputs
from src.pipelines.training.utility import normalized_utility


def metrics(labels: np.ndarray, probabilities: np.ndarray, groups: np.ndarray, threshold: float) -> dict[str, Any]:
    result = _metric_set(np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=np.float32),
                         np.asarray(groups), float(threshold))
    result["Recall"] = result["Sensitivity"]
    result["n_rows"] = int(len(labels))
    result["n_patients"] = int(len(set(np.asarray(groups).tolist())))
    result["threshold"] = float(threshold)
    return result


def select_threshold(labels: np.ndarray, probabilities: np.ndarray, groups: np.ndarray,
                     grid: tuple[float, float, float]) -> tuple[float, float, list[dict]]:
    """Threshold maximising normalized Utility on the CALIBRATION cohort."""
    start, stop, step = grid
    by_label, by_prob = group_patient_outputs(np.asarray(groups), np.asarray(labels, dtype=int),
                                              np.asarray(probabilities, dtype=np.float32))
    curve = []
    for threshold in np.round(np.arange(start, stop + step / 2, step), 6):
        curve.append({"threshold": float(threshold),
                      "utility": normalized_utility(by_label, by_prob, float(threshold))})
    best = max(curve, key=lambda item: (item["utility"], -item["threshold"]))
    return best["threshold"], best["utility"], curve


def latency_ms_per_1k(model, X: np.ndarray, repeats: int = 3) -> float:
    sample = X[: min(1000, len(X))]
    model.predict_proba(sample)  # warm-up
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict_proba(sample)
        timings.append((time.perf_counter() - started) * 1000.0)
    return float(np.median(timings) * 1000.0 / max(len(sample), 1))
