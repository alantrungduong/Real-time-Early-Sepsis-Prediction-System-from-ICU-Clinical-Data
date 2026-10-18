# Big Data pipeline — runbook

How to run every part of the Phase 1 system from a clean checkout. The
architecture and the measured results are in
[`BIGDATA_ARCHITECTURE.md`](BIGDATA_ARCHITECTURE.md) and
[`BIGDATA_FINAL_REPORT.md`](BIGDATA_FINAL_REPORT.md).

> **Research prototype.** Nothing here is a clinical tool. Scores come from a
> model trained on the retrospective PhysioNet/CinC 2019 corpus.

---

## 0. Prerequisites

| | Needed for | Notes |
|---|---|---|
| Python 3.11+ with `pip install -r requirements.txt` | everything | pins `pyspark==4.1.3` |
| **JDK 17+** (`JAVA_HOME` set) | local Spark | A JDK, not a JRE: on Windows the filesystem shim is compiled on first use |
| Docker Desktop (WSL2 backend) | cluster, HDFS, Kafka | ~11 GiB RAM for the VM; images ≈ 5 GB |
| The PhysioNet corpus under `data/raw/` | everything | see the README *Dataset* section |
| The frozen model `artifacts/models/reference_baseline_v1/` | scoring | produced by `scripts/run_reference_baseline.py`; not committed |
| The split table `artifacts/splits/holdout_v1_patients.csv` | Silver | `python scripts/create_frozen_holdout.py` rebuilds it; `--verify` checks the digest |

### Windows note

Spark on Windows normally needs `winutils.exe`, which Apache does not ship.
This project avoids it with a 60-line filesystem shim of its own
(`tools/hadoop-windows-shim`), compiled with the local JDK the first time a
Spark session starts. It is never used inside Docker.

---

## 1. Batch pipeline — local Spark (no Docker)

```bash
python scripts/bigdata/run_batch_pipeline.py --label spark_local_1x
```

Raw PSV → `data/lake/bronze` → `silver` → `gold/features_v1` →
`gold/predictions_v1`, then the hold-out is scored and compared with the frozen
metrics. The report lands in `reports/bigdata/spark_local_1x.json`; the key
line is `reproduces frozen metrics exactly: True`.

Quick run on a subset: `--sample-patients 400` (metrics will then not match the
frozen hold-out, which is expected).

## 2. Parity and streaming tests

```bash
pytest tests/test_spark_parity.py tests/test_streaming.py tests/test_serving.py
```

`test_spark_parity.py` compares every transformation family between Pandas
and Spark; `test_streaming.py` includes a Structured Streaming run that is
stopped and restarted from its checkpoint.

---

## 3. Cluster: HDFS + Spark standalone

```bash
docker compose -f docker/compose.yaml build        # first time only (~10 min)
docker compose -f docker/compose.yaml up -d        # namenode, 2 datanodes, master, 2 workers
```

| UI | URL |
|---|---|
| HDFS NameNode | http://localhost:9870 |
| Spark Master | http://localhost:8080 |
| Spark workers | http://localhost:8081, http://localhost:8082 |

Check: `docker exec sepsis-bigdata-namenode-1 hdfs dfsadmin -report` shows
`Live datanodes (2)`; the Spark Master page shows 2 ALIVE workers.

### Ingest the corpus into the HDFS landing zone

```bash
docker exec sepsis-bigdata-namenode-1 hdfs dfs -mkdir -p /sepsis/landing
docker exec sepsis-bigdata-namenode-1 hdfs dfs -put -f -t 8 /landing/physionet /sepsis/landing/
```

`data/raw` is mounted read-only at `/landing/physionet` in the namenode
container. 40,336 small files make this slow (see the report: the small-files
problem).

### Run the batch pipeline on the cluster

```bash
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
  python scripts/bigdata/run_batch_pipeline.py --label spark_cluster_1x \
  --raw-dir hdfs://namenode:8020/sepsis/landing/physionet
```

The driver runs in the `spark-client` container; executors run on the two
workers; every zone lives in HDFS under `/sepsis/{bronze,silver,gold}`. The
report's `executors` block lists the worker executors and their task counts,
read from Spark's REST API.

---

## 4. Streaming

### 4a. Local, no Docker (fastest way to see it work)

```bash
python scripts/bigdata/demo_local_stream.py --patients 25 --hour-interval 3
streamlit run app/streamlit_app.py      # page "Real-time pipeline"
```

### 4b. Kafka + Spark cluster

```bash
docker compose -f docker/compose.yaml --profile streaming up -d kafka

# terminal 1 — the streaming job (driver in spark-client, executors on the workers)
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
  python scripts/bigdata/run_streaming.py --source kafka --label stream_cluster --run-seconds 600

# terminal 2 — replay hold-out patients as a bedside feed (one ICU hour / second)
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
  python scripts/bigdata/stream_producer.py --patients 100 --hour-interval 1 --duplicate-every 50

# terminal 3 — dashboard on the host
streamlit run app/streamlit_app.py
```

Topics: `icu.vitals` (4 partitions, keyed by patient) and `sepsis.alerts`.
Kafka is also reachable from the host at `localhost:9094`.

Recovery: stop the streaming job at any point and start it again with the same
`--label`. It resumes from the checkpoint in HDFS; every patient-hour is still
scored exactly once (this is what `test_streaming.py` checks locally).

---

## 5. Benchmarks

```bash
python scripts/bigdata/benchmark_scaling.py --engine pandas --scales 1 --label scaling_pandas_1x
python scripts/bigdata/benchmark_scaling.py --engine pandas --scales 5 --label scaling_pandas_5x
SPARK_SHUFFLE_PARTITIONS=64 SPARK_DRIVER_MEMORY=5g \
  python scripts/bigdata/benchmark_scaling.py --engine spark --scales 1,5,10,20 --label scaling_spark_local
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
  python scripts/bigdata/benchmark_scaling.py --engine spark --scales 1,5 --label scaling_spark_cluster_1x5x
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client \
  python scripts/bigdata/benchmark_scaling.py --engine spark --scales 10 --label scaling_spark_cluster_10x
python scripts/bigdata/summarize_benchmarks.py     # tables + chart from the JSON reports
```

The cluster benchmarks read Silver from HDFS, so run the cluster batch
pipeline (section 3) first. Parity over a whole split:
`python scripts/bigdata/parity_report.py --split holdout`. The HDFS
small-files measurement (`reports/bigdata/hdfs_small_files.json`) times
`hdfs dfs -put` of the 40,336 files against the same bytes as one file.

Stop the Docker stack while running the local benchmarks: an idle stack still
holds several GiB of the same RAM.

---

## 6. Shutting down

```bash
docker compose -f docker/compose.yaml --profile streaming --profile jobs down        # keep HDFS data
docker compose -f docker/compose.yaml --profile streaming --profile jobs down -v     # also delete HDFS/Kafka volumes
```

HDFS and Kafka data live in named Docker volumes, i.e. inside Docker Desktop's
disk image (on `C:` by default). The local lake (`data/lake/`) and Spark
scratch (`.spark_tmp/`) live next to the repository.
