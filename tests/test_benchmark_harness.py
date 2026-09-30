"""The benchmark harness must produce comparable, well-formed results.

A reference baseline is only useful if later runs report the same fields in the
same units, so these tests pin the result schema and the measurement method.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.shared.paths import PROJECT_ROOT

benchmark = pytest.importorskip(
    "scripts.benchmark_pandas_baseline",
    reason="benchmark harness requires psutil",
)

REQUIRED_TOP_LEVEL = {
    "label", "generated_at", "dataset", "environment",
    "stages", "total_seconds", "peak_rss_gib",
}
REQUIRED_STAGE_FIELDS = {
    "stage", "seconds", "peak_rss_bytes", "peak_rss_gib",
    "rss_before_gib", "rss_delta_gib",
}
REQUIRED_ENVIRONMENT = {
    "os", "cpu", "cpu_cores_physical", "cpu_cores_logical",
    "ram_total_gib", "python", "pandas", "numpy", "xgboost",
}


def test_environment_captures_everything_needed_to_compare_runs() -> None:
    env = benchmark.environment()
    assert REQUIRED_ENVIRONMENT <= set(env)
    assert env["cpu_cores_logical"] >= env["cpu_cores_physical"] >= 1
    assert env["ram_total_gib"] > 0
    # Available RAM matters as much as total; a busy machine skews timings.
    assert "ram_available_gib_at_start" in env


def test_peak_sampler_measures_process_rss_not_object_size() -> None:
    """The sampler must see a real allocation, and never report zero."""
    import numpy as np

    with benchmark.PeakMemorySampler(interval=0.01) as sampler:
        block = np.ones(48 * 1024 * 1024 // 8, dtype=np.float64)  # ~48 MiB
        block[:] = 2.0
        time.sleep(0.15)
        del block
    assert sampler.peak_bytes > 0
    # RSS of a live Python process with numpy loaded is comfortably over 16 MiB.
    assert sampler.peak_bytes > 16 * 1024 * 1024


def test_stage_records_timing_and_memory() -> None:
    bench = benchmark.Benchmark("unit-test")
    with bench.stage("demo", rows=1000, patients=10) as record:
        time.sleep(0.05)
        record["rows"] = 2000

    assert len(bench.stages) == 1
    stage = bench.stages[0]
    assert REQUIRED_STAGE_FIELDS <= set(stage)
    assert stage["stage"] == "demo"
    assert stage["seconds"] >= 0.05
    assert stage["rows"] == 2000
    assert stage["rows_per_sec"] == pytest.approx(2000 / stage["seconds"], rel=0.05)
    assert stage["peak_rss_gib"] > 0


def test_stage_records_even_when_the_body_raises() -> None:
    """A failed stage must still be measured, so failures are comparable too."""
    bench = benchmark.Benchmark("unit-test")
    with pytest.raises(RuntimeError):
        with bench.stage("boom", rows=10):
            raise RuntimeError("stage failed")
    assert len(bench.stages) == 1
    assert bench.stages[0]["stage"] == "boom"
    assert "seconds" in bench.stages[0]


def test_total_seconds_is_monotonic() -> None:
    bench = benchmark.Benchmark("unit-test")
    first = bench.total_seconds()
    time.sleep(0.02)
    assert bench.total_seconds() >= first


@pytest.mark.parametrize(
    "label", ["scale_2000", "scale_2000_before_slope_opt", "full_corpus_data"]
)
def test_existing_benchmark_results_match_the_schema(label: str) -> None:
    path = PROJECT_ROOT / "reports" / "benchmarks" / f"{label}.json"
    if not path.is_file():
        pytest.skip(f"{label} benchmark has not been run on this machine")

    result = json.loads(path.read_text(encoding="utf-8"))
    assert REQUIRED_TOP_LEVEL <= set(result)
    assert REQUIRED_ENVIRONMENT <= set(result["environment"])
    assert result["dataset"]["patients"] > 0
    assert result["dataset"]["rows"] > 0
    assert result["total_seconds"] > 0
    assert result["peak_rss_gib"] > 0

    stage_names = [stage["stage"] for stage in result["stages"]]
    assert stage_names[:3] == ["raw_read", "silver_prepare", "gold_materialize"]
    for stage in result["stages"]:
        assert REQUIRED_STAGE_FIELDS <= set(stage), stage["stage"]
        assert stage["seconds"] >= 0

    # The canonical key invariant is asserted by the harness itself.
    invariant = result["key_invariant"]
    assert invariant["rows_match_keys"] is True
    assert invariant["keys_unique"] is True


def test_benchmark_results_are_comparable_across_runs() -> None:
    """Runs must describe the same stages in the same units to be comparable."""
    directory = PROJECT_ROOT / "reports" / "benchmarks"
    before = directory / "scale_2000_before_slope_opt.json"
    after = directory / "scale_2000.json"
    if not (before.is_file() and after.is_file()):
        pytest.skip("Scaling benchmarks have not been run on this machine")

    a = json.loads(before.read_text(encoding="utf-8"))
    b = json.loads(after.read_text(encoding="utf-8"))
    assert [s["stage"] for s in a["stages"]] == [s["stage"] for s in b["stages"]]
    assert a["dataset"]["rows"] == b["dataset"]["rows"], "same input, different timing"
    assert a["n_features"] == b["n_features"], "the optimisation must not change feature width"


def test_slope_optimisation_did_not_change_the_feature_width() -> None:
    """The closed-form slope is a speed change only — the schema must be identical."""
    directory = PROJECT_ROOT / "reports" / "benchmarks"
    before = directory / "scale_2000_before_slope_opt.json"
    after = directory / "scale_2000.json"
    if not (before.is_file() and after.is_file()):
        pytest.skip("Scaling benchmarks have not been run on this machine")

    a = json.loads(before.read_text(encoding="utf-8"))
    b = json.loads(after.read_text(encoding="utf-8"))
    assert a["matrix_shape"] == b["matrix_shape"]
    assert a["key_invariant"]["patients"] == b["key_invariant"]["patients"]
