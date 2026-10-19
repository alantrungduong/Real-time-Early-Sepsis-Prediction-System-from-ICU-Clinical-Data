"""Check that the Docker stack is ready for the live demo; print a PASS/FAIL list.

    python scripts/bigdata/demo_preflight.py            # waits up to 180 s per check
    python scripts/bigdata/demo_preflight.py --create-topics

Exit code 0 only if every check passes. If it fails, run the fallback demo in
docs/DEMO_BIGDATA.md instead of debugging live.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

NAMENODE, KAFKA = "sepsis-bigdata-namenode-1", "sepsis-bigdata-kafka-1"
TOPICS = {"icu.vitals": 4, "sepsis.alerts": 1}


def _run(*command: str, timeout: int = 60) -> str:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}  # Git Bash would rewrite /opt/... paths
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    except (subprocess.TimeoutExpired, FileNotFoundError) as error:
        return f"ERROR {error}"
    return (result.stdout or "") + (result.stderr or "")


def _wait(check, seconds: float) -> tuple[bool, str]:
    deadline = time.time() + seconds
    detail = ""
    while True:
        ok, detail = check()
        if ok or time.time() >= deadline:
            return ok, detail
        time.sleep(3)


def docker_up():
    out = _run("docker", "info", "--format", "{{.ServerVersion}}")
    return (out.strip()[:1].isdigit(), f"Docker server {out.strip()}")


def hdfs_ready():
    mode = _run("docker", "exec", NAMENODE, "hdfs", "dfsadmin", "-safemode", "get")
    report = _run("docker", "exec", NAMENODE, "hdfs", "dfsadmin", "-report")
    live = next((line.strip() for line in report.splitlines() if "Live datanodes" in line), "no report")
    return ("OFF" in mode and "(2)" in live, f"safemode {'OFF' if 'OFF' in mode else 'ON/unknown'}, {live}")


def spark_ready():
    try:
        with urllib.request.urlopen("http://localhost:8080/json/", timeout=5) as response:
            master = json.loads(response.read())
    except Exception as error:  # noqa: BLE001
        return False, f"master unreachable ({error})"
    alive = [w for w in master["workers"] if w["state"] == "ALIVE"]
    return len(alive) >= 2, f"master {master['status']}, {len(alive)} ALIVE workers, {master['cores']} cores"


def lake_ready():
    out = _run("docker", "exec", NAMENODE, "hdfs", "dfs", "-ls", "/sepsis/bronze", "/sepsis/silver", "/sepsis/gold")
    found = [name for name in ("physionet_raw", "patient_hours", "features_v1", "predictions_v1") if name in out]
    return len(found) == 4, f"zones present: {', '.join(found) or 'none'}"


def kafka_ready(create: bool):
    def check():
        listed = _run("docker", "exec", KAFKA, "/opt/kafka/bin/kafka-topics.sh",
                      "--bootstrap-server", "localhost:9092", "--list")
        missing = [t for t in TOPICS if t not in listed.split()]
        if missing and create and "ERROR" not in listed:
            for topic in missing:
                _run("docker", "exec", KAFKA, "/opt/kafka/bin/kafka-topics.sh", "--bootstrap-server",
                     "localhost:9092", "--create", "--if-not-exists", "--topic", topic,
                     "--partitions", str(TOPICS[topic]), "--replication-factor", "1")
            return False, "topics created, re-checking"
        return not missing, ("topics " + ", ".join(TOPICS)) if not missing else f"missing topics {missing}"
    return check


def model_present():
    root = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "models", "reference_baseline_v1")
    ok = os.path.isfile(os.path.join(root, "model.json"))
    return ok, "frozen reference_baseline_v1 found" if ok else "artifacts/models/reference_baseline_v1 missing"


def python_env():
    """The demo's Python must have the pinned PySpark AND Streamlit in one interpreter.

    On machines with several Pythons, `python` and `streamlit` can resolve to
    different installations; this catches it before the demo instead of during it.
    """
    import importlib.util

    missing = [m for m in ("pyspark", "streamlit", "pandas", "xgboost", "psutil")
               if importlib.util.find_spec(m) is None]
    if missing:
        return False, f"{sys.executable} lacks {missing}; activate the env from requirements.txt"
    import pyspark

    ok = pyspark.__version__ == "4.1.3"
    return ok, f"{sys.executable} (pyspark {pyspark.__version__}{'' if ok else ', expected 4.1.3'})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wait", type=float, default=180.0)
    parser.add_argument("--create-topics", action="store_true")
    args = parser.parse_args(argv)
    checks = [
        ("Python environment", python_env),
        ("Docker daemon", docker_up),
        ("Frozen model on disk", model_present),
        ("HDFS: out of safe mode, 2 DataNodes", hdfs_ready),
        ("Spark: master + 2 workers", spark_ready),
        ("HDFS lake: Bronze/Silver/Gold", lake_ready),
        ("Kafka topics", kafka_ready(args.create_topics)),
    ]
    failed = 0
    for name, check in checks:
        ok, detail = _wait(check, args.wait)
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<38} {detail}", flush=True)
    print("\nREADY for the live demo." if not failed else f"\n{failed} check(s) failed: use the fallback demo.")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
