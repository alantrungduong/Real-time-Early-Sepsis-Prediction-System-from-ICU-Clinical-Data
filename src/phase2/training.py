"""Multi-model training for one simulation cycle, tracked in MLflow.

For each algorithm: fit on the snapshot's training part → package a serving
bundle → score the CALIBRATION cohort through the serving path and pick the
threshold that maximises Utility → score the PROMOTION cohort and log the
validation metrics. The hold-out is never loaded here.

Resumable: a finished algorithm leaves ``data/phase2/runs/<cycle>/<model>.json``
and is skipped on re-run.
"""

from __future__ import annotations

import gc
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.phase2 import evaluation, models, snapshots, splits
from src.phase2.config import (
    ARTIFACT_DIR, DATA_DIR, PREPROCESSOR_DIR, git_commit, load_phase2_config, read_json, tracking_uri, write_json,
)
from src.phase2.serving import SepsisModel, write_bundle

RUN_DIR = DATA_DIR / "runs"
BUNDLE_DIR = ARTIFACT_DIR / "bundles"


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("sklearn", "xgboost", "lightgbm", "catboost", "numpy", "pandas", "mlflow"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = "missing"
    return out


def _assert_training_cohorts(train: snapshots.Part) -> None:
    forbidden = set(train.keys["p2_cohort"]) & set(splits.NEVER_TRAIN)
    if forbidden:
        raise RuntimeError(f"Training data contains forbidden cohorts: {sorted(forbidden)}")


def train_cycle(snapshot_id: str, cycle_id: str, model_names: list[str] | None = None,
                eval_snapshot: str = "cycle0") -> list[dict[str, Any]]:
    import mlflow

    from src.bigdata.monitoring import ProcessTreeSampler
    from src.phase2.mlflow_model import SepsisBundlePyfunc

    cfg = load_phase2_config()
    threads = int(cfg["training"]["max_threads"])
    grid = tuple(float(v) for v in cfg["selection"]["threshold_grid"])
    manifest = snapshots.snapshot_manifest(snapshot_id)
    preprocessor_dir = PREPROCESSOR_DIR / manifest["preprocessing_version"]
    model_names = list(model_names or cfg["training"]["models"])

    mlflow.set_tracking_uri(tracking_uri())
    import os

    from src.phase2.config import ensure_utf8_stdio

    ensure_utf8_stdio()
    # Fail fast instead of hanging on exponential back-off if the server rejects uploads.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")
    experiment = mlflow.set_experiment(os.environ.get("SEPSIS_MLFLOW_EXPERIMENT", cfg["mlflow"]["experiment"]))

    print(f"[{cycle_id}] loading snapshot {snapshot_id}", flush=True)
    train = snapshots.load_training_part(snapshot_id)
    _assert_training_cohorts(train)
    calibration = snapshots.load_split_part(eval_snapshot, "calibration")
    promotion = snapshots.load_split_part(eval_snapshot, "promotion")
    overlap = (set(train.groups) & set(calibration.groups)) | (set(train.groups) & set(promotion.groups))
    if overlap:
        raise RuntimeError(f"{len(overlap)} patients appear in both training and validation")
    data_info = {
        "train_rows": len(train), "train_patients": int(len(set(train.groups))),
        "train_positive_rows": int(train.y.sum()),
        "calibration_rows": len(calibration), "calibration_patients": int(len(set(calibration.groups))),
        "promotion_rows": len(promotion), "promotion_patients": int(len(set(promotion.groups))),
    }
    print(f"[{cycle_id}] {data_info}", flush=True)

    results = []
    for name in model_names:
        checkpoint = RUN_DIR / cycle_id / f"{name}.json"
        done = read_json(checkpoint)
        if done:
            print(f"[{cycle_id}] {name}: already trained (run {done['run_id']}), skipping", flush=True)
            results.append(done)
            continue
        print(f"[{cycle_id}] {name}: training ...", flush=True)
        started = time.perf_counter()
        with ProcessTreeSampler() as sampler:
            estimator, params = models.fit_model(name, train.X, train.y, calibration.X, calibration.y, threads)
        train_seconds = time.perf_counter() - started

        bundle_dir = BUNDLE_DIR / cycle_id / name
        meta = {
            "algorithm": name, "framework": models.load_model_config(name)["framework"],
            "execution_mode": models.load_model_config(name)["execution_mode"],
            "cycle_id": cycle_id, "snapshot_id": snapshot_id,
            "split_sha256": manifest["split_sha256"], "feature_schema_sha256": manifest["feature_schema_sha256"],
            "preprocessing_version": manifest["preprocessing_version"],
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        write_bundle(bundle_dir, estimator, preprocessor_dir, 0.5, meta)
        del estimator
        gc.collect()

        # Score through the serving contract, exactly as batch/streaming will.
        served = SepsisModel.from_dir(bundle_dir)
        cal_prob = served.predict_proba(calibration.X)
        threshold, cal_utility, curve = evaluation.select_threshold(calibration.y, cal_prob, calibration.groups, grid)
        (bundle_dir / "threshold.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
        served = SepsisModel.from_dir(bundle_dir)
        promo_prob = served.predict_proba(promotion.X)
        val = evaluation.metrics(promotion.y, promo_prob, promotion.groups, threshold)
        latency = evaluation.latency_ms_per_1k(served, promotion.X)
        size_mb = (bundle_dir / "model.joblib").stat().st_size / 1e6

        with mlflow.start_run(run_name=f"{cycle_id}-{name}") as run:
            mlflow.set_tags({
                "algorithm": name, "cycle_id": cycle_id, "snapshot_id": snapshot_id,
                "dataset_version": manifest["dataset_version"], "split_version": manifest["split_version"],
                "split_sha256": manifest["split_sha256"],
                "feature_schema_sha256": manifest["feature_schema_sha256"],
                "preprocessing_version": manifest["preprocessing_version"],
                "source_gold_path": manifest["source_gold_path"], "git_commit": git_commit(),
                "execution_mode": meta["execution_mode"], "selection_cohort": "promotion",
                "threshold_cohort": "calibration",
            })
            mlflow.log_params({f"p_{k}": v for k, v in params.items()})
            mlflow.log_params({"threshold": threshold, **{k: v for k, v in data_info.items()}})
            mlflow.log_metrics({
                **{f"val_{k}": float(v) for k, v in val.items() if isinstance(v, (int, float))},
                "cal_utility_at_threshold": cal_utility, "train_seconds": train_seconds,
                "latency_ms_per_1k_rows": latency, "model_size_mb": size_mb,
                "train_peak_rss_gib": sampler.peak_bytes / 1024**3,
            })
            mlflow.log_dict({"confusion_matrix": val["ConfusionMatrix"], "threshold_curve": curve},
                            "evaluation/validation.json")
            mlflow.log_dict(_versions(), "environment/versions.json")
            mlflow.pyfunc.log_model(
                name="model", python_model=SepsisBundlePyfunc(), artifacts={"bundle": str(bundle_dir)},
                pip_requirements=[f"{k}=={v}" for k, v in _versions().items()
                                  if k in ("xgboost", "lightgbm", "catboost", "numpy", "pandas")]
                + ["scikit-learn", "joblib"],
            )
            run_id = run.info.run_id

        result = {
            "cycle_id": cycle_id, "snapshot_id": snapshot_id, "algorithm": name, "run_id": run_id,
            "experiment_id": experiment.experiment_id, "execution_mode": meta["execution_mode"],
            "threshold": threshold, "calibration_utility": cal_utility, "validation": val,
            "train_seconds": round(train_seconds, 2), "latency_ms_per_1k_rows": round(latency, 3),
            "model_size_mb": round(size_mb, 3), "train_peak_rss_gib": round(sampler.peak_bytes / 1024**3, 3),
            "params": params, "data": data_info, "bundle_dir": str(bundle_dir.relative_to(ARTIFACT_DIR.parents[1])),
        }
        write_json(checkpoint, result)
        results.append(result)
        print(f"[{cycle_id}] {name}: AUPRC={val['AUPRC']:.4f} AUROC={val['AUROC']:.4f} "
              f"Utility={val['Utility']:.4f} thr={threshold} train={train_seconds:.1f}s", flush=True)
        del served, cal_prob, promo_prob
        gc.collect()
    return results
