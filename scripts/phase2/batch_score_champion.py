"""Distributed batch inference of a Phase 2 bundle over HDFS Gold ``features_p2``.

    # 1) on the host: pin the champion to a concrete version and download its bundle
    python scripts/phase2/batch_score_champion.py --resolve-only
    # 2) on the cluster (driver in spark-client, executors on the workers):
    docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
        python scripts/phase2/batch_score_champion.py --cohorts replay_w1,replay_w2

Writes ``gold/predictions_p2`` (HDFS) and a local export of the scored cohorts
(``data/phase2/predictions/<label>``) used to check streaming == batch.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.phase2.config import ARTIFACT_DIR, DATA_DIR, REPORT_DIR, read_json, write_json  # noqa: E402

PINNED = ARTIFACT_DIR / "batch_pinned_model.json"


def resolve() -> dict:
    from src.phase2 import registry
    from src.phase2.serving import SepsisModel

    bundle, info = registry.download_bundle(registry.CHAMPION)
    record = {"version": info["version"], "run_id": info["run_id"], "algorithm": info["tags"].get("algorithm"),
              "bundle_dir": bundle.resolve().relative_to(_ROOT).as_posix(),
              "bundle_sha256": SepsisModel.content_sha256(bundle),
              "label": f"{info['tags'].get('algorithm')}-v{info['version']}",
              "resolved_at": datetime.now(timezone.utc).isoformat()}
    write_json(PINNED, record)
    print(json.dumps(record, indent=2))
    return record


def score(cohorts: list[str]) -> dict:
    from pyspark.sql import functions as F

    from src.bigdata.lake import lake_root, zone_path
    from src.bigdata.monitoring import StageTimer, executor_summary
    from src.bigdata.session import get_spark
    from src.phase2.serving import SepsisModel

    pinned = read_json(PINNED)
    if not pinned:
        raise SystemExit("Run with --resolve-only on the host first")
    bundle_dir = _ROOT / pinned["bundle_dir"]
    label = pinned["label"]
    payload = SepsisModel.dir_to_bytes(bundle_dir)
    SepsisModel.from_bytes(payload)  # validate before broadcasting

    spark = get_spark("sepsis-phase2-batch-score", ui=True)
    root = lake_root()
    gold = spark.read.parquet(zone_path("gold", "features_p2", root)).where(F.col("p2_cohort").isin(cohorts))
    broadcast = spark.sparkContext.broadcast(payload)
    schema = ("patient_id string, ICULOS int, source string, p2_cohort string, SepsisLabel int, "
              "risk_score float, prediction int, model_version string")

    def _score(batches):
        import numpy as np
        import pandas as pd

        from src.phase2.serving import SepsisModel as Model

        model = Model.from_bytes(broadcast.value, label)
        for batch in batches:
            if batch.empty:
                continue
            matrix = np.stack(batch["features"].to_numpy()).astype(np.float32)
            probabilities = model.predict_proba(matrix)
            yield pd.DataFrame({"patient_id": batch["patient_id"].astype(str), "ICULOS": batch["ICULOS"].astype("int32"),
                                "source": batch["source"].astype(str), "p2_cohort": batch["p2_cohort"].astype(str),
                                "SepsisLabel": batch["SepsisLabel"].astype("int32"), "risk_score": probabilities,
                                "prediction": model.decide(probabilities), "model_version": label})

    timer = StageTimer()
    out_hdfs = zone_path("gold", "predictions_p2", root)
    export = (DATA_DIR / "predictions" / label).resolve()
    with timer.stage("batch_inference") as record:
        scored = gold.mapInPandas(_score, schema)
        scored.write.mode("overwrite").partitionBy("p2_cohort").parquet(out_hdfs)
        written = spark.read.parquet(out_hdfs)
        record["rows"] = written.count()
        written.select("patient_id", "ICULOS", "risk_score", "prediction", "model_version") \
            .write.mode("overwrite").parquet(export.as_uri())
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": pinned, "cohorts": cohorts,
              "hdfs_output": out_hdfs, "stages": timer.stages, "executors": executor_summary(spark)}
    spark.stop()
    write_json(REPORT_DIR / "batch_inference_champion.json", report)
    print(json.dumps({"rows": timer.stages[0]["rows"], "seconds": timer.stages[0]["seconds"]}, indent=2))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resolve-only", action="store_true")
    parser.add_argument("--cohorts", default="replay_w1,replay_w2")
    args = parser.parse_args(argv)
    if args.resolve_only:
        resolve()
    else:
        score(args.cohorts.split(","))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
