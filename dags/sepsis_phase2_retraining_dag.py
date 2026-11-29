"""Phase 2 automated retraining (Airflow 3 SDK).

    discover_outcomes ─► check_eligibility ─► retrain_and_decide ─► publish_report

* ``discover_outcomes`` drains delayed labels (Kafka ``icu.outcomes`` and/or the
  outcomes inbox) into the validated ledger.
* ``check_eligibility`` skips the run gracefully when fewer than
  ``retraining.min_new_patients`` newly labelled patients exist.
* ``retrain_and_decide`` builds an immutable snapshot (HDFS-Gold features +
  delayed labels), trains the candidates, compares them with the current
  champion on the promotion cohort and promotes or retains. It runs in the
  ``sepsis_training`` pool (1 slot) so two trainings never share the RAM.
* Idempotent: an unchanged training set is never retrained (see
  ``src/phase2/retraining.py``).

Schedule: ``SEPSIS_RETRAIN_SCHEDULE`` (default ``@daily``); for the demo the
DAG is triggered manually — simulated time is accelerated, nobody waits weeks.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task
from airflow.sdk.exceptions import AirflowSkipException

SCHEDULE = os.environ.get("SEPSIS_RETRAIN_SCHEDULE", "@daily")
KAFKA = os.environ.get("KAFKA_BOOTSTRAP") or None
MODELS = [m for m in os.environ.get("SEPSIS_RETRAIN_MODELS", "").split(",") if m] or None


@dag(
    dag_id="sepsis_phase2_retraining",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["sepsis", "phase2", "mlops"],
)
def sepsis_phase2_retraining():
    @task
    def discover_outcomes() -> dict:
        from src.phase2 import retraining

        return retraining.discover(KAFKA)

    @task
    def check_eligibility(_discovered: dict) -> int:
        from src.phase2 import outcomes
        from src.phase2.config import load_phase2_config

        ledger = outcomes.labelled_patients()
        state = outcomes.ingested_state()
        new = [p for p in ledger["patient_id"].astype(str).unique() if p not in state]
        minimum = int(load_phase2_config()["retraining"]["min_new_patients"])
        if len(new) < minimum:
            raise AirflowSkipException(f"{len(new)} new labelled patients < {minimum}; champion retained")
        return len(new)

    @task(pool="sepsis_training", execution_timeout=timedelta(hours=2))
    def retrain_and_decide(_n_new: int) -> dict:
        from src.phase2 import retraining

        record = retraining.run_cycle(model_names=MODELS, kafka_bootstrap=None)
        return {k: record.get(k) for k in ("cycle_id", "status", "decision", "challenger_version")}

    @task
    def publish_report(result: dict) -> str:
        from src.phase2.config import REPORT_DIR

        print(f"retraining result: {result}")
        return str(REPORT_DIR / "retraining_summary.json")

    publish_report(retrain_and_decide(check_eligibility(discover_outcomes())))


sepsis_phase2_retraining()
