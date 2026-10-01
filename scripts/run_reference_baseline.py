"""Train and freeze the pre-Big-Data reference baseline (Phase 0.5B, Parts G-J).

    python scripts/run_reference_baseline.py

What it does, in order:

1. **Train** the unchanged `team_v1` workflow on the *development* side of the
   frozen `holdout_v1` split only.
2. **Evaluate exactly once** on the hold-out side, reporting Full plus Set A and
   Set B as diagnostic cohorts.
3. **Compare** against the currently served `sepsyd` model on the same cohort.
4. **Freeze** everything to `reports/baseline/reference_baseline_v1.json`.

Deliberate properties:

* The hold-out frame is not even loaded until training and model selection have
  finished, so it cannot influence them.
* Development and hold-out patient files are read separately rather than loading
  all 40,336 patients and filtering, which roughly halves peak memory.
* The candidate is **registered but never promoted** —
  `artifacts/current_model.json` is not touched.
* Nothing about the CV configuration is reduced: candidates, folds, features,
  lookback and patient count all come from `configs/retraining.yaml` as-is.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import psutil

from scripts.benchmark_pandas_baseline import Benchmark, environment
from src.pipelines.config import load_config, load_schema, resolve_project_path
from src.pipelines.processing.feature_builder import canonicalize_patient_frame
from src.pipelines.processing.silver_pipeline import _read_patient
from src.pipelines.registry.model_registry import register_model
from src.pipelines.splits.holdout import DEVELOPMENT, HOLDOUT, load_split, split_patient_ids
from src.pipelines.training.evaluator import _metric_set
from src.pipelines.training.trainer import train_final_model


def _read_patients(raw_dir: Path, wanted: set[str], schema: dict) -> pd.DataFrame:
    paths = [p for p in sorted(raw_dir.rglob("*.psv"), key=lambda p: p.stem) if p.stem in wanted]
    if len(paths) != len(wanted):
        missing = len(wanted) - len(paths)
        raise SystemExit(f"{missing} patient file(s) from the split are missing under {raw_dir}")
    return canonicalize_patient_frame(
        pd.concat([_read_patient(path, schema) for path in paths], ignore_index=True)
    )


def _cohort_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    sources: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Full plus per-hospital-system metrics, all from the same metric function."""
    results = {"Full": _metric_set(labels, probabilities, groups, threshold)}
    for cohort in sorted(set(sources.tolist())):
        mask = sources == cohort
        if mask.sum() == 0:
            continue
        cohort_labels = labels[mask]
        if len(set(cohort_labels.tolist())) < 2:
            results[f"Set{cohort}"] = {
                "skipped": "cohort has a single label class; AUROC/AUPRC undefined",
                "n_rows": int(mask.sum()),
            }
            continue
        results[f"Set{cohort}"] = _metric_set(
            cohort_labels, probabilities[mask], groups[mask], threshold
        )
        results[f"Set{cohort}"]["n_rows"] = int(mask.sum())
        results[f"Set{cohort}"]["n_patients"] = int(len(set(groups[mask].tolist())))
    results["Full"]["n_rows"] = int(len(labels))
    results["Full"]["n_patients"] = int(len(set(groups.tolist())))
    return results


def _evaluate_team_v1(model_dir: Path, frame: pd.DataFrame, config: dict, schema: dict):
    import xgboost as xgb

    from src.pipelines.processing.model_matrix import build_model_matrix
    from src.pipelines.processing.preprocessor import FittedPreprocessor
    from src.shared.math import sigmoid

    fitted = FittedPreprocessor.from_dict(
        json.loads((model_dir / "preprocessor.json").read_text(encoding="utf-8"))
    )
    booster = xgb.Booster()
    booster.load_model(model_dir / "model.json")
    threshold = float(json.loads((model_dir / "threshold.json").read_text(encoding="utf-8"))["threshold"])

    built = build_model_matrix(frame, fitted, config)
    expected = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))["columns"]
    if built.feature_names != expected:
        raise SystemExit("Hold-out feature order does not match the trained artifact")

    margins = booster.predict(
        xgb.DMatrix(built.matrix, feature_names=built.feature_names), output_margin=True
    )
    probabilities = sigmoid(margins)
    labels = built.labels(schema["label_column"]).astype(int)
    groups = built.groups()
    sources = built.frame["source"].astype(str).to_numpy()
    return _cohort_metrics(labels, probabilities, groups, sources, threshold), threshold


def _evaluate_sepsyd(frame: pd.DataFrame, schema: dict, limit_patients: int | None):
    """Score the currently served Sepsyd model on the same hold-out patients.

    Sepsyd rescores the whole stay for every hour (O(T^2) with a per-hour
    `predict` call), so this is far slower than team_v1 and can be sampled.
    """
    from src.inference.loader import ModelLoader
    from src.inference.pipelines.sepsyd import SepsydPipeline
    from src.shared.paths import CURRENT_MODEL_MANIFEST

    artifact = ModelLoader(CURRENT_MODEL_MANIFEST).get_artifact()
    if artifact.pipeline != "sepsyd":
        return None, {"skipped": f"active pipeline is {artifact.pipeline!r}, not sepsyd"}

    pipeline = SepsydPipeline()
    patient_ids = list(dict.fromkeys(frame["patient_id"].tolist()))
    sampled = patient_ids if limit_patients is None else patient_ids[:limit_patients]

    all_labels, all_probs, all_groups, all_sources = [], [], [], []
    for index, patient_id in enumerate(sampled, start=1):
        patient = frame[frame["patient_id"] == patient_id]
        results = pipeline.predict_patient(patient.reset_index(drop=True), artifact)
        all_labels.append(patient[schema["label_column"]].to_numpy(dtype=int))
        all_probs.append(results["risk_score"].to_numpy())
        all_groups.append(np.full(len(patient), patient_id))
        all_sources.append(patient["source"].astype(str).to_numpy())
        if index % 500 == 0:
            print(f"    sepsyd: {index:,}/{len(sampled):,} patients", flush=True)

    metrics = _cohort_metrics(
        np.concatenate(all_labels),
        np.concatenate(all_probs),
        np.concatenate(all_groups),
        np.concatenate(all_sources),
        float(artifact.threshold),
    )
    return metrics, {
        "model_version": artifact.version,
        "pipeline": artifact.pipeline,
        "threshold": float(artifact.threshold),
        "n_patients_scored": len(sampled),
        "n_patients_available": len(patient_ids),
        "sampled": limit_patients is not None and len(sampled) < len(patient_ids),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="reference_baseline_v1")
    parser.add_argument("--sepsyd-limit", type=int, default=None,
                        help="Score only the first N hold-out patients with Sepsyd")
    parser.add_argument("--skip-sepsyd", action="store_true")
    parser.add_argument("--output-dir", default=str(_ROOT / "reports" / "baseline"))
    parser.add_argument("--checkpoint-dir", default=str(_ROOT / ".checkpoints"),
                        help="Where the cross-validation result is checkpointed")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore an existing CV checkpoint and recompute from scratch")
    args = parser.parse_args(argv)

    config = load_config()
    schema = load_schema()
    raw_dir = resolve_project_path(config["data"]["raw_dir"])
    split_dir = resolve_project_path(config["holdout"]["manifest_dir"])
    split_version = config["holdout"]["split_version"]

    table, split_metadata = load_split(split_dir, split_version)
    development_ids = split_patient_ids(table, DEVELOPMENT)
    holdout_ids = split_patient_ids(table, HOLDOUT)
    if development_ids & holdout_ids:
        raise SystemExit("Frozen split is not disjoint; refusing to run")

    print(f"\nReference baseline '{args.label}'")
    print(f"  split        : {split_version} (seed {split_metadata['seed']})")
    print(f"  development  : {len(development_ids):,} patients")
    print(f"  hold-out     : {len(holdout_ids):,} patients  (untouched until evaluation)")
    print(f"  CV config    : {len(config['cross_validation']['candidates'])} candidates x "
          f"{config['cross_validation']['search_n_splits']}-fold search, then "
          f"{config['cross_validation']['finalization_n_splits']}-fold finalization\n")

    bench = Benchmark(args.label)
    scratch = _ROOT / ".benchmark_scratch" / args.label
    scratch.mkdir(parents=True, exist_ok=True)

    # ---------------- Part G: training on development only ----------------
    with bench.stage("development_read", patients=len(development_ids)) as record:
        development = _read_patients(raw_dir, development_ids, schema)
        record["rows"] = len(development)
    n_dev_rows = len(development)
    print(f"\n  development: {development['patient_id'].nunique():,} patients, {n_dev_rows:,} rows")
    print(f"  septic rows: {int(development[schema['label_column']].sum()):,}\n")

    from src.pipelines.training.cv_search import run_training_workflow

    # Cross-validation is by far the longest stage. Checkpoint its result so a
    # later failure cannot discard hours of completed folds, as happened once.
    checkpoint = Path(args.checkpoint_dir) / f"{args.label}_cv_result.joblib"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    with bench.stage("training_workflow", rows=n_dev_rows, patients=len(development_ids)) as record:
        if checkpoint.is_file() and not args.no_resume:
            import joblib

            cv_result = joblib.load(checkpoint)
            record["resumed_from_checkpoint"] = str(checkpoint)
            print(f"    resumed cross-validation from {checkpoint}", flush=True)
        else:
            cv_result = run_training_workflow(development, config, schema)
            import joblib

            joblib.dump(cv_result, checkpoint)
            record["checkpoint_written"] = str(checkpoint)
        record["mean_auprc"] = cv_result["mean_auprc"]
        record["std_auprc"] = cv_result["std_auprc"]
        record["mean_utility"] = cv_result["mean_utility"]
        record["best_threshold"] = cv_result["best_threshold"]
        record["mean_best_iteration"] = cv_result["mean_best_iteration"]

    with bench.stage("final_fit", rows=n_dev_rows, patients=len(development_ids)) as record:
        candidate_dir = scratch / "candidate"
        if candidate_dir.exists():
            shutil.rmtree(candidate_dir)
        trained = train_final_model(
            development, config, schema, cv_result, candidate_dir, split_version
        )
        record["n_features"] = trained["n_features"]

    del development

    # ---------------- Part H: hold-out, touched exactly once ---------------
    with bench.stage("holdout_read", patients=len(holdout_ids)) as record:
        holdout = _read_patients(raw_dir, holdout_ids, schema)
        record["rows"] = len(holdout)
    n_holdout_rows = len(holdout)
    print(f"\n  hold-out: {holdout['patient_id'].nunique():,} patients, {n_holdout_rows:,} rows")
    print(f"  septic rows: {int(holdout[schema['label_column']].sum()):,}\n")

    with bench.stage("holdout_evaluation", rows=n_holdout_rows, patients=len(holdout_ids)) as record:
        team_metrics, threshold = _evaluate_team_v1(candidate_dir, holdout, config, schema)
        record["threshold"] = threshold
        record["auprc"] = team_metrics["Full"]["AUPRC"]

    # Write metrics into the candidate so it satisfies REQUIRED_ARTIFACTS.
    (candidate_dir / "metrics.json").write_text(
        json.dumps(team_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )

    # ---------------- Part I: Sepsyd on the same cohort --------------------
    sepsyd_metrics, sepsyd_info = None, {"skipped": "disabled with --skip-sepsyd"}
    if not args.skip_sepsyd:
        with bench.stage("sepsyd_evaluation", rows=n_holdout_rows, patients=len(holdout_ids)):
            sepsyd_metrics, sepsyd_info = _evaluate_sepsyd(holdout, schema, args.sepsyd_limit)

    del holdout

    # ---------------- Register (never promote) -----------------------------
    model_root = resolve_project_path(config["model_registry"]["root_dir"])
    registered = register_model(candidate_dir, model_root, args.label)
    print(f"\n  registered (NOT promoted): {registered}")

    # ---------------- Part J: freeze --------------------------------------
    feature_config = config["features"]
    result = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "statement": (
            "This is the frozen single-machine Pandas/XGBoost reference baseline "
            "used for evaluating the subsequent Big Data migration."
        ),
        "dataset": {
            "source": "PhysioNet/CinC Challenge 2019",
            "version": "1.0.0",
            "url": "https://physionet.org/content/challenge-2019/1.0.0/",
            "patients": int(split_metadata["counts"]["n_patients"]),
            "rows": int(split_metadata["counts"]["n_rows"]),
        },
        "split": {
            "split_version": split_version,
            "seed": split_metadata["seed"],
            "strategy": split_metadata["strategy"],
            "holdout_fraction": split_metadata["holdout_fraction"],
            "strata_columns": split_metadata["strata_columns"],
            "assignment_sha256": split_metadata["assignment_sha256"],
            "counts": split_metadata["counts"],
        },
        "model": {
            "pipeline": "team_v1",
            "model_type": "xgboost.Booster (custom weighted log-loss objective)",
            "model_format": "xgboost_json",
            "feature_schema_version": feature_config["feature_set"],
            "n_features": trained["n_features"],
            "lookback_hours": feature_config["lookback_hours"],
            "moving_window_hours": feature_config["moving_window_hours"],
            "delta_lag_hours": feature_config["delta_lag_hours"],
            "positive_weight": config["model"]["positive_weight"],
            "selected_params": cv_result["best_params"],
            "num_boost_round": cv_result["mean_best_iteration"],
            "threshold": threshold,
            "registered_as": str(registered),
            "promoted": False,
        },
        "cross_validation": {
            "search_n_splits": cv_result["search_n_splits"],
            "finalization_n_splits": cv_result["finalization_n_splits"],
            "candidates": config["cross_validation"]["candidates"],
            "mean_auprc": cv_result["mean_auprc"],
            "std_auprc": cv_result["std_auprc"],
            "mean_utility": cv_result["mean_utility"],
            "folds": cv_result["folds"],
            "search_results": [
                {k: v for k, v in r.items() if k not in ("folds", "oof_probabilities")}
                for r in cv_result["search_results"]
            ],
        },
        "ml_results": {"team_v1": team_metrics, "sepsyd": sepsyd_metrics, "sepsyd_info": sepsyd_info},
        "system_results": {
            "stages": bench.stages,
            "total_seconds": bench.total_seconds(),
            "peak_rss_gib": round(
                max((s["peak_rss_bytes"] for s in bench.stages), default=0) / 2**30, 3
            ),
        },
        "environment": environment(),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{args.label}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    shutil.rmtree(scratch, ignore_errors=True)

    full = team_metrics["Full"]
    print(f"\n  {'HOLD-OUT (team_v1)':<22}AUROC={full['AUROC']:.4f}  AUPRC={full['AUPRC']:.4f}  "
          f"Utility={full['Utility']:.4f}  threshold={threshold:.2f}")
    print(f"  {'TOTAL':<22}{result['system_results']['total_seconds']:,.0f}s   "
          f"peak {result['system_results']['peak_rss_gib']:.2f} GiB")
    print(f"\nFrozen to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
