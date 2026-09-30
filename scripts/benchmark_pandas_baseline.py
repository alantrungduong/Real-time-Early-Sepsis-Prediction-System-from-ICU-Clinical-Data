"""Measure the single-machine Pandas/XGBoost baseline, stage by stage.

This is the reference the PySpark migration will be compared against, so the
measurement has to be honest about what it did:

* Peak memory is **sampled process RSS** (psutil, background thread), not the
  size of Python objects. Object sizes systematically under-report the real
  peak because they miss copies inside pandas/numpy/XGBoost.
* Every stage records wall-clock seconds, rows, patients and rows/sec, so a
  stage that scales badly is visible on its own rather than hidden in a total.
* ``--limit-patients`` runs a subset so scaling can be measured before
  committing to a multi-hour full-corpus run.

    python scripts/benchmark_pandas_baseline.py --limit-patients 1000
    python scripts/benchmark_pandas_baseline.py --stages data --split development
    python scripts/benchmark_pandas_baseline.py --stages all --label full_corpus

Results land in ``reports/benchmarks/<label>.json``. Intermediate data goes to a
scratch directory that is removed unless ``--keep-intermediate`` is passed.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import psutil

from src.pipelines.config import load_config, load_schema, resolve_project_path
from src.pipelines.processing.feature_builder import canonicalize_patient_frame
from src.pipelines.processing.model_matrix import build_model_matrix
from src.pipelines.processing.preprocessor import fit_preprocessor
from src.pipelines.processing.silver_pipeline import _read_patient
from src.pipelines.splits.holdout import DEVELOPMENT, HOLDOUT, load_split, split_patient_ids


class PeakMemorySampler:
    """Sample this process's RSS on a background thread to capture the peak."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.process = psutil.Process()
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.process.memory_info().rss
            except psutil.Error:  # process went away; nothing useful to record
                return
            self.peak_bytes = max(self.peak_bytes, rss)
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemorySampler":
        self.peak_bytes = self.process.memory_info().rss
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


class Benchmark:
    def __init__(self, label: str) -> None:
        self.label = label
        self.stages: list[dict[str, Any]] = []
        self.process = psutil.Process()
        self.started = time.perf_counter()

    @contextmanager
    def stage(self, name: str, *, rows: int | None = None, patients: int | None = None):
        """Time one stage and capture its peak RSS.

        ``rows``/``patients`` may be set afterwards through the yielded dict,
        for stages whose size is only known once they have run.
        """
        record: dict[str, Any] = {"stage": name, "rows": rows, "patients": patients}
        rss_before = self.process.memory_info().rss
        print(f"  [{name}] ...", end="", flush=True)
        start = time.perf_counter()
        with PeakMemorySampler() as sampler:
            try:
                yield record
            finally:
                elapsed = time.perf_counter() - start
                record["seconds"] = round(elapsed, 3)
                record["peak_rss_bytes"] = sampler.peak_bytes
                record["peak_rss_gib"] = round(sampler.peak_bytes / 2**30, 3)
                record["rss_before_gib"] = round(rss_before / 2**30, 3)
                record["rss_delta_gib"] = round((sampler.peak_bytes - rss_before) / 2**30, 3)
                if record.get("rows"):
                    record["rows_per_sec"] = round(record["rows"] / elapsed, 1) if elapsed else None
                self.stages.append(record)
                print(
                    f" {elapsed:8.2f}s  peak {record['peak_rss_gib']:5.2f} GiB"
                    + (f"  {record['rows_per_sec']:>10,.0f} rows/s" if record.get("rows_per_sec") else "")
                )

    def total_seconds(self) -> float:
        return round(time.perf_counter() - self.started, 3)


def environment() -> dict[str, Any]:
    import sklearn
    import xgboost

    vm = psutil.virtual_memory()
    cpu_name = platform.processor()
    try:  # a readable model name beats the AMD64 family string on Windows
        import subprocess

        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            cpu_name = out.stdout.strip()
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu": cpu_name,
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gib": round(vm.total / 2**30, 2),
        "ram_available_gib_at_start": round(vm.available / 2**30, 2),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "xgboost": xgboost.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _selected_patient_files(
    raw_dir: Path, split_filter: str | None, config: dict, limit: int | None
) -> list[Path]:
    paths = sorted(raw_dir.rglob("*.psv"), key=lambda p: p.stem)
    if split_filter:
        split_dir = resolve_project_path(config["holdout"]["manifest_dir"])
        table, _ = load_split(split_dir, config["holdout"]["split_version"])
        wanted = split_patient_ids(table, split_filter)
        paths = [p for p in paths if p.stem in wanted]
        if not paths:
            raise SystemExit(f"No patient files matched split {split_filter!r}")
    if limit:
        paths = paths[:limit]
    return paths


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config()
    schema = load_schema()
    raw_dir = resolve_project_path(config["data"]["raw_dir"])
    bench = Benchmark(args.label)

    scratch = Path(args.scratch_dir) if args.scratch_dir else Path(
        _ROOT / ".benchmark_scratch" / args.label
    )
    scratch.mkdir(parents=True, exist_ok=True)

    paths = _selected_patient_files(raw_dir, args.split, config, args.limit_patients)
    print(f"\nBenchmark '{args.label}': {len(paths):,} patient files"
          f"{f' from split {args.split}' if args.split else ''}")
    print(f"scratch: {scratch}\n")

    # ---- Stage 1: raw file reading -------------------------------------
    with bench.stage("raw_read", patients=len(paths)) as record:
        frames = [_read_patient(path, schema) for path in paths]
        raw = pd.concat(frames, ignore_index=True)
        del frames
        record["rows"] = len(raw)
        record["bytes_on_disk"] = sum(p.stat().st_size for p in paths)

    n_rows = len(raw)
    n_patients = raw["patient_id"].nunique()
    print(f"\n  corpus: {n_patients:,} patients, {n_rows:,} rows\n")

    # ---- Stage 2: cleaning / Silver -------------------------------------
    with bench.stage("silver_prepare", rows=n_rows, patients=n_patients) as record:
        from src.pipelines.processing.preprocessor import filter_absolute_outliers

        silver = filter_absolute_outliers(raw)
        silver = silver.sort_values(["patient_id", "ICULOS"], kind="stable").reset_index(drop=True)
        silver_path = scratch / "silver.parquet"
        silver.to_parquet(silver_path, index=False)
        record["output_bytes"] = silver_path.stat().st_size
    del raw

    # ---- Stage 3: Gold ---------------------------------------------------
    with bench.stage("gold_materialize", rows=n_rows, patients=n_patients) as record:
        gold = canonicalize_patient_frame(silver)
        gold_path = scratch / "gold.parquet"
        gold.to_parquet(gold_path, index=False)
        record["output_bytes"] = gold_path.stat().st_size
        record["n_columns"] = gold.shape[1]
    del silver

    # ---- Stage 4: preprocessor fit + feature engineering -----------------
    with bench.stage("preprocessor_fit", rows=n_rows, patients=n_patients) as record:
        fitted = fit_preprocessor(gold, config, schema)
        record["n_feature_columns"] = len(fitted.feature_columns)
        record["n_log_columns"] = len(fitted.log_columns)

    # ---- Stage 5: model matrix (feature engineering + lookback) ----------
    with bench.stage("model_matrix_build", rows=n_rows, patients=n_patients) as record:
        built = build_model_matrix(gold, fitted, config)
        record["n_features"] = len(built.feature_names)
        record["matrix_shape"] = list(built.matrix.shape)
        record["matrix_bytes"] = int(built.matrix.nbytes)

    result_extra: dict[str, Any] = {
        "n_features": len(built.feature_names),
        "matrix_shape": list(built.matrix.shape),
    }

    # Canonical key invariant must hold end to end.
    keys = built.keys
    result_extra["key_invariant"] = {
        "rows_match_keys": len(keys) == len(built.matrix),
        "keys_unique": not keys.duplicated(["patient_id", "ICULOS"]).any(),
        "patients": int(keys["patient_id"].nunique()),
    }

    if args.stages == "data":
        del built, gold
        return _finish(bench, args, scratch, n_rows, n_patients, result_extra)

    # ---- Stage 6: training workflow --------------------------------------
    del built
    from src.pipelines.training.cv_search import run_training_workflow
    from src.pipelines.training.trainer import train_final_model

    with bench.stage("training_workflow", rows=n_rows, patients=n_patients) as record:
        cv_result = run_training_workflow(gold, config, schema)
        record["mean_auprc"] = cv_result["mean_auprc"]
        record["best_threshold"] = cv_result["best_threshold"]
        record["mean_best_iteration"] = cv_result["mean_best_iteration"]
        record["n_folds_total"] = (
            len(config["cross_validation"]["candidates"]) * int(config["cross_validation"]["search_n_splits"])
            + int(config["cross_validation"]["finalization_n_splits"])
        )

    with bench.stage("final_fit", rows=n_rows, patients=n_patients) as record:
        model_dir = scratch / "candidate"
        if model_dir.exists():
            shutil.rmtree(model_dir)
        trained = train_final_model(gold, config, schema, cv_result, model_dir, "benchmark")
        record["n_features"] = trained["n_features"]

    result_extra["cv_result"] = {
        key: value for key, value in cv_result.items()
        if key not in ("oof_probabilities", "search_results")
    }
    result_extra["model_dir"] = str(model_dir)
    return _finish(bench, args, scratch, n_rows, n_patients, result_extra)


def _finish(bench, args, scratch, n_rows, n_patients, extra) -> dict[str, Any]:
    result = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "limit_patients": args.limit_patients,
        "stages_run": args.stages,
        "dataset": {"patients": n_patients, "rows": n_rows},
        "environment": environment(),
        "stages": bench.stages,
        "total_seconds": bench.total_seconds(),
        "peak_rss_gib": round(max((s["peak_rss_bytes"] for s in bench.stages), default=0) / 2**30, 3),
        **extra,
    }

    output = Path(args.output_dir) / f"{args.label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if not args.keep_intermediate:
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"\n  {'TOTAL':<22}{result['total_seconds']:>10.2f}s   peak {result['peak_rss_gib']:.2f} GiB")
    print(f"\nWritten to {output}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="baseline", help="Name for the result file")
    parser.add_argument("--split", choices=[DEVELOPMENT, HOLDOUT], default=None,
                        help="Restrict to one side of the frozen split")
    parser.add_argument("--limit-patients", type=int, default=None,
                        help="Use only the first N patient files (for scaling curves)")
    parser.add_argument("--stages", choices=["data", "all"], default="data",
                        help="'data' stops after the model matrix; 'all' also trains")
    parser.add_argument("--output-dir", default=str(_ROOT / "reports" / "benchmarks"))
    parser.add_argument("--scratch-dir", default=None)
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args(argv)

    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
