"""Measurement helpers for Spark jobs.

Spark does its work in a JVM child process and in Python worker processes, so
the RSS of the Python driver alone badly under-reports memory. The sampler here
sums RSS over the whole process tree. Executor-side evidence (which executors
ran how many tasks) comes from Spark's own REST API, so a claim of distributed
execution rests on Spark's accounting rather than on configuration.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from contextlib import contextmanager
from typing import Any

import psutil

GIB = 1024**3


class ProcessTreeSampler:
    """Background sampler of summed RSS across this process and its descendants."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int:
        root = psutil.Process()
        total = 0
        for process in [root, *root.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self._sample())
            self._stop.wait(self.interval)

    def __enter__(self) -> "ProcessTreeSampler":
        self.peak_bytes = self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self._sample())


class StageTimer:
    """Wall-clock, host CPU time and process-tree peak RSS for each named stage."""

    def __init__(self) -> None:
        self.stages: list[dict[str, Any]] = []
        self.started = time.perf_counter()

    @contextmanager
    def stage(self, name: str, **fields: Any):
        record: dict[str, Any] = {"stage": name, **fields}
        cpu_before = psutil.cpu_times()
        start = time.perf_counter()
        with ProcessTreeSampler() as sampler:
            try:
                yield record
            finally:
                elapsed = time.perf_counter() - start
                cpu_after = psutil.cpu_times()
                busy = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
                record["seconds"] = round(elapsed, 3)
                record["peak_tree_rss_gib"] = round(sampler.peak_bytes / GIB, 3)
                record["host_cpu_seconds"] = round(busy, 1)
                rows = record.get("rows")
                if rows and elapsed > 0:
                    record["rows_per_sec"] = round(rows / elapsed, 1)
                self.stages.append(record)
                rate = f"  {record['rows_per_sec']:>12,.0f} rows/s" if "rows_per_sec" in record else ""
                print(
                    f"  [{name}] {elapsed:9.2f}s  peak tree RSS {sampler.peak_bytes / GIB:5.2f} GiB{rate}",
                    flush=True,
                )

    def total_seconds(self) -> float:
        return round(time.perf_counter() - self.started, 3)


def executor_summary(spark) -> dict[str, Any]:
    """Per-executor task accounting from the Spark UI REST API.

    Returns a record carrying the reason if the UI is unavailable, so a missing
    measurement is visible rather than silently absent.
    """
    context = spark.sparkContext
    url = context.uiWebUrl
    summary: dict[str, Any] = {
        "master": context.master,
        "app_id": context.applicationId,
        "default_parallelism": context.defaultParallelism,
    }
    if not url:
        summary["executors"] = None
        summary["reason"] = "Spark UI disabled; executor accounting unavailable"
        return summary
    try:
        endpoint = f"{url}/api/v1/applications/{context.applicationId}/allexecutors"
        with urllib.request.urlopen(endpoint, timeout=10) as response:
            executors = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001 - recorded, not swallowed
        summary["executors"] = None
        summary["reason"] = f"REST API unavailable: {error}"
        return summary
    summary["executors"] = [
        {
            "id": executor["id"],
            "host_port": executor.get("hostPort"),
            "cores": executor.get("totalCores"),
            "completed_tasks": executor.get("completedTasks"),
            "failed_tasks": executor.get("failedTasks"),
            "task_time_ms": executor.get("totalDuration"),
            "is_active": executor.get("isActive"),
        }
        for executor in executors
    ]
    workers = [e for e in summary["executors"] if e["id"] != "driver"]
    summary["n_worker_executors"] = len(workers)
    summary["worker_tasks"] = sum(e["completed_tasks"] or 0 for e in workers)
    summary["driver_tasks"] = sum(
        e["completed_tasks"] or 0 for e in summary["executors"] if e["id"] == "driver"
    )
    return summary
