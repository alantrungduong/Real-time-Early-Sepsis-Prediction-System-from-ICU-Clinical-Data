"""Model-specific adapters behind one training interface.

Every adapter returns an object with ``fit`` and ``predict_proba`` (sklearn
convention). Class imbalance is handled with training-only weights
(``class_weight`` or ``scale_pos_weight``); validation data is never
rebalanced. Boosting models early-stop on the CALIBRATION cohort, never on the
promotion cohort or the hold-out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.shared.paths import PROJECT_ROOT

MODEL_CONFIG_DIR = PROJECT_ROOT / "configs" / "phase2_models"
MODEL_NAMES = ("logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "catboost")


def load_model_config(name: str) -> dict[str, Any]:
    return yaml.safe_load((MODEL_CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _pos_weight(y: np.ndarray, cap: float) -> float:
    positives = float(y.sum())
    negatives = float(len(y) - positives)
    return float(min(negatives / max(positives, 1.0), cap))


def fit_model(name: str, X: np.ndarray, y: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray,
              threads: int) -> tuple[Any, dict[str, Any]]:
    """Train one algorithm; returns (fitted estimator, effective parameters)."""
    params = dict(load_model_config(name)["parameters"])
    info: dict[str, Any] = {}
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", **params))
        model.fit(X, y)
    elif name == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier

        model = DecisionTreeClassifier(random_state=42, **params)
        model.fit(X, y)
    elif name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(random_state=42, n_jobs=threads, **params)
        model.fit(X, y)
        model.set_params(n_jobs=1)  # serving runs one thread per Spark task
    elif name == "xgboost":
        from xgboost import XGBClassifier

        cap = float(params.pop("max_scale_pos_weight"))
        params["scale_pos_weight"] = _pos_weight(y, cap)
        model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", n_jobs=threads,
                              random_state=42, **params)
        model.fit(X, y, eval_set=[(X_eval, y_eval)], verbose=False)
        info["best_iteration"] = int(model.best_iteration)
        model.set_params(n_jobs=1)
    elif name == "lightgbm":
        import lightgbm as lgb

        cap = float(params.pop("max_scale_pos_weight"))
        rounds = int(params.pop("early_stopping_rounds"))
        params["scale_pos_weight"] = _pos_weight(y, cap)
        # metric= replaces the default binary_logloss. Without it, early stopping
        # also watched logloss, which rises from round 1 under scale_pos_weight=40,
        # and stopped training after ONE tree (observed: best_iteration == 1).
        model = lgb.LGBMClassifier(objective="binary", metric="average_precision", n_jobs=threads,
                                   random_state=42, verbose=-1, **params)
        model.fit(X, y, eval_set=[(X_eval, y_eval)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(rounds, verbose=False)])
        info["best_iteration"] = int(model.best_iteration_ or params["n_estimators"])
        model.set_params(n_jobs=1)
    elif name == "catboost":
        from catboost import CatBoostClassifier

        cap = float(params.pop("max_scale_pos_weight"))
        rounds = int(params.pop("early_stopping_rounds"))
        params["scale_pos_weight"] = _pos_weight(y, cap)
        model = CatBoostClassifier(loss_function="Logloss", eval_metric="PRAUC", thread_count=threads,
                                   random_seed=42, verbose=False, allow_writing_files=False,
                                   od_type="Iter", od_wait=rounds, **params)
        model.fit(X, y, eval_set=(X_eval, y_eval), use_best_model=True)
        info["best_iteration"] = int(model.get_best_iteration() or 0)
        # CatBoost forbids set_params after fit; its prediction thread count is
        # left at the library default (documented in FINAL_LIMITATIONS.md).
    else:
        raise ValueError(f"Unknown model {name!r}")
    info["scale_pos_weight"] = params.get("scale_pos_weight")
    return model, {**load_model_config(name)["parameters"], **{k: v for k, v in info.items() if v is not None}}


def config_path(name: str) -> Path:
    return MODEL_CONFIG_DIR / f"{name}.yaml"
