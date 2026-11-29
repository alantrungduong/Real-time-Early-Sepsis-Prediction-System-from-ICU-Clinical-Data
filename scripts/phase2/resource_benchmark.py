"""Resource-scaling benchmark: the SAME 1x workload on different executor allocations.

    python scripts/phase2/resource_benchmark.py            # runs the configs on the Docker cluster

Workload = Phase 1 scaling workload at 1x (HDFS Silver -> 415 features -> frozen
model -> probabilities, noop sink), via scripts/bigdata/benchmark_scaling.py.
Each configuration is a separate driver container; only spark.cores.max /
spark.executor.cores change. All executors share ONE physical machine, so this
measures resource allocation within a host, not multi-machine scalability.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [  # (total cores, cores per executor, executor memory)
    (1, 1, "1g"),
    (2, 2, "1g"),
    (4, 2, "1g"),
]


def run_one(cores: int, per_executor: int, memory: str) -> dict:
    label = f"p2_resource_{cores}c_{per_executor}pe"
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    cmd = ["docker", "compose", "-f", "docker/compose.yaml", "--profile", "jobs", "run", "--rm",
           "-e", f"SPARK_CORES_MAX={cores}", "-e", f"SPARK_EXECUTOR_CORES={per_executor}",
           "-e", f"SPARK_EXECUTOR_MEMORY={memory}", "-e", "SPARK_DRIVER_MEMORY=1g", "spark-client",
           "python", "scripts/bigdata/benchmark_scaling.py", "--engine", "spark", "--scales", "1",
           "--label", label, "--report-dir", "/opt/sepsis/reports/phase2/resource_runs"]
    log = ROOT / "logs" / f"{label}.log"
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    report_path = ROOT / "reports" / "phase2" / "resource_runs" / f"{label}.json"
    if code != 0 or not report_path.is_file():
        return {"label": label, "status": f"failed (exit {code}); see logs/{label}.log"}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    stage = next(s for s in report["stages"] if s.get("scale") == 1)
    executors = report.get("executors") or {}
    workers = [e for e in (executors.get("executors") or []) if e["id"] != "driver"]
    return {"label": label, "status": "ok", "total_cores": cores, "executor_cores": per_executor,
            "executors": len(workers), "executor_memory": memory, "seconds": stage["seconds"],
            "rows": stage["rows"], "rows_per_sec": stage.get("rows_per_sec"),
            "worker_tasks": executors.get("worker_tasks"), "driver_tasks": executors.get("driver_tasks")}


def main() -> int:
    runs = [run_one(*config) for config in CONFIGS]
    ok = [r for r in runs if r["status"] == "ok"]
    base = next((r for r in ok if r["total_cores"] == 1), None)
    for r in ok:
        r["speedup_vs_1_core"] = round(base["seconds"] / r["seconds"], 3) if base else None
    rows = {r["rows"] for r in ok}
    result = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "workload": "1x corpus (1,552,210 rows): Silver -> 415 features -> frozen model, noop sink",
              "machine_note": "All executors are containers on ONE physical machine (6.2 GB Docker VM) while an "
                              "unrelated workload also ran on the host; not multi-machine scaling.",
              "output_consistency": "identical row count across configs" if len(rows) == 1 else f"row counts differ: {rows}",
              "runs": runs}
    out = ROOT / "reports" / "phase2" / "resource_benchmark.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
