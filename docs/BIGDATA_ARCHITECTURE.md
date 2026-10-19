# Big Data architecture — Real-time Early Sepsis Warning

Phase 1 of the migration contract
([`BIGDATA_MIGRATION_CONTRACT.md`](BIGDATA_MIGRATION_CONTRACT.md)): move the
frozen single-machine Pandas pipeline onto Spark, HDFS and Kafka **without
changing what it computes**. Measured results are in
[`BIGDATA_FINAL_REPORT.md`](BIGDATA_FINAL_REPORT.md); how to run everything is
in [`RUNBOOK_BIGDATA.md`](RUNBOOK_BIGDATA.md).

> Research prototype, not a clinical diagnostic tool.

---

## 1. System overview

```
                       ┌──────────────────────────── Docker network "sepsis" ─────────────────────────────┐
 PhysioNet PSV files   │                                                                                   │
 (40,336 patients) ────┼─► HDFS landing ─► Bronze ─► Silver ─► Gold features ─► Gold predictions          │
                       │   (hdfs dfs -put)    Spark batch job: driver in spark-client,                     │
                       │                      executors on spark-worker-1 / spark-worker-2                 │
                       │                                                                                   │
 Bedside replay ───────┼─► Kafka icu.vitals ─► Spark Structured Streaming ─► per-patient state ─► score    │
 (stream_producer)     │   (keyed by patient)   Bronze stream events │ Silver accepted │ Gold scores       │
                       │                                            └─► alerts ─► Kafka sepsis.alerts      │
                       └─────────────────────────────────────────────────┬─────────────────────────────────┘
                                                                         │ serving Parquet (bind mount)
                                                                         ▼
                                                        Streamlit dashboard (host): "Real-time pipeline"
```

| Layer | Technology | Where it runs |
|---|---|---|
| Storage | HDFS 3.4.1: 1 NameNode + 2 DataNodes, replication 2 | Docker |
| Batch compute | Spark 4.1.3 standalone: 1 master + 2 workers (2 cores, 2 GB each) | Docker |
| Messaging | Kafka 3.9.1, KRaft single node | Docker |
| Stream compute | Spark Structured Streaming, `applyInPandasWithState` | Docker or local |
| Model | frozen `reference_baseline_v1` (XGBoost, 415 features, threshold 0.45) | broadcast to executors |
| Serving | Parquet per micro-batch + Streamlit | host |

The same code runs locally (`local[*]`, local filesystem) and on the cluster
(`spark://spark-master:7077`, HDFS). Two environment variables select which:
`SPARK_MASTER` and `SEPSIS_LAKE_ROOT`.

---

## 2. Data lake zones

| Zone | Dataset | Content | Partitioning |
|---|---|---|---|
| Landing | `/sepsis/landing/physionet/training_set{A,B}/*.psv` | the corpus, byte-for-byte | as published |
| Bronze | `bronze/physionet_raw` | every value as the **string** in the file, plus lineage: `patient_id`, `raw_set`, `source_file`, `ingest_row_id`, `ingest_batch_id`, `ingested_at` | `raw_set` |
| Silver | `silver/patient_hours` | typed doubles, `NaN`→NULL, `source` A/B, frozen split label; contract-checked | `dataset_split` |
| Gold | `gold/features_v1` | keys, label, `features: array<float>[415]` in model order | `dataset_split` |
| Gold | `gold/predictions_v1` | keys, label, `risk_score` (float32), `prediction`, `model_version` | `dataset_split` |
| Bronze (stream) | `bronze/stream_events/run=<label>` | every delivered event, duplicates included, with Kafka partition/offset/timestamp | — |
| Silver (stream) | `silver/stream_events/run=<label>` | accepted events: de-duplicated, ordered per patient | `batch_id` |
| Gold (stream) | `gold/stream_{scores,alerts}/run=<label>` | one score per accepted patient-hour; alerts on transitions | `batch_id` |

### Why Bronze keeps strings

A Bronze zone that already parsed numbers would have silently fixed (or
broken) whatever the parser did. Keeping the file's own text means Silver's
rules can change and be re-run without re-ingesting.

### Why Silver does not clip impossible values

The DAG's old Silver step set HR/O2Sat/Temp outside physiological ranges to
NaN. The frozen reference model was trained **without** that step, so applying
it here would change model inputs. Silver reports the count instead (14 O2Sat
values on this corpus) and keeps them.

---

## 3. The invariants and where each is enforced

| Invariant | Mechanism | Evidence |
|---|---|---|
| `(patient_id, ICULOS)` unique | Silver validation counts duplicates; non-zero fails the run | `silver_quality.violations` in every report |
| Deterministic temporal order | every window is `partitionBy(patient_id).orderBy(ICULOS)`; nothing relies on physical row order | parity test with reversed input file order |
| Each file already in time order | Silver checks ICULOS strictly increases in file order (`ingest_row_id`) | `non_increasing_iculos_in_file_order = 0` |
| Patient-level split isolation | split comes from the frozen `holdout_v1` table, verified by SHA-256 on load | `split.assignment_sha256` in the report |
| Causal features only | every frame ends at `currentRow`; lags look backwards | streaming = batch per hour (a future hour cannot have leaked) |
| Identical feature definitions & missingness | one Spark function per Pandas function, NULL ≡ NaN | 15 family-by-family parity tests |
| Hold-out untouched by tuning | the batch job scores it once with the frozen threshold | metrics equal the frozen ones exactly |
| `source` is metadata only | never in the 83 model columns | `test_source_is_not_a_model_feature` |
| ICULOS is a sequence, not a clock | never used as a watermark or event time | streaming orders and dedups in state |

---

## 4. Feature engineering on Spark

The 415 features are 83 standardized columns × 5 lookback hours. The 83 come
from six Pandas functions, each ported one-to-one in `src/bigdata/features.py`:

| Family | Pandas | Spark |
|---|---|---|
| Imputation | per-patient `ffill`, then fitted (Age, Gender) median, then default | `last(ignorenulls)` over `unboundedPreceding..currentRow`; broadcast lookup join on an integer key |
| Moving (w=6) | `rolling(6, min_periods=1).mean/var`, closed-form OLS slope | `avg` / `var_samp` / five `sum`s over `rowsBetween(-5, 0)` |
| Delta | `groupby().diff(1).fillna(0)` | `col - lag(col, 1)`, coalesce 0 |
| Scores | qSOFA, NEWS via `np.select` | `when` chains in the same order, inclusive bounds, same gaps |
| Expanding | `expanding().mean/min/max` | over `unboundedPreceding..currentRow` |
| Mask | `EtCO2.notna()` | `isNotNull` |

Then signed log → fitted fill → z-score (fitted statistics from the frozen
preprocessor) and the 5-hour lookback with `lag(k)`, cast to float32 and packed
into one `array<float>` in exactly the model's feature order.

### Two performance traps, found by measurement

* A `withColumn` loop re-analyzes the whole plan on every call.
* The (Age, Gender) lookup first built as a `create_map` literal cost one py4j
  round trip per entry: **90 s of driver time** for one table. A broadcast
  join made it 0.56 s. Total plan construction went from 109 s to ~7 s for the
  same plan.

These timings come from a throwaway profiling script run during development
and were not kept as an artifact; they explain a design choice, they are not a
benchmark result.

---

## 5. Inference

`src/bigdata/inference.py` broadcasts the booster bytes and scores with
`mapInPandas`, one XGBoost thread per task. The sigmoid and the `>=`
threshold comparison happen in numpy on float32, exactly as in the Pandas
evaluator, so a probability sitting exactly on the threshold is classified the
same way by both. **This is inference only**: nothing is trained, tuned,
re-thresholded or promoted. `artifacts/current_model.json` still serves
`v1 / sepsyd`.

---

## 6. Streaming design

| Concern | Decision | Why |
|---|---|---|
| State | `applyInPandasWithState`, keyed by `patient_id` | per-patient history is the natural unit; Spark handles partitioning, checkpointing and recovery |
| Features | recomputed over the patient's full history on each update | expanding features (mean/min/max since admission) make a bounded-window incremental scheme inexact; the single-patient builder is bit-identical to batch |
| Duplicates | first delivery wins, by ICULOS in state | Kafka is at-least-once |
| Late events | inserted and scored correctly, flagged `late=1`; later scores already emitted are not retracted | a correct late score is better than silently dropping it |
| Event time | none; ICULOS is not a clock | using it as a watermark would be meaningless |
| Alerts | on threshold **transitions** | one alert per episode, not one per hour |
| Eviction | processing-time timeout in continuous mode | discharged patients must leave state |
| Exactly-once outputs | each micro-batch overwrites `batch_id=<n>/` | a replayed batch replaces itself instead of appending a copy |

### Two bugs found by running it, not by reading it

* **`availableNow` never terminated.** With a processing-time state timeout,
  Spark schedules a no-data batch on every trigger. Drains now run without the
  timeout.
* **A timed stop cut a micro-batch in half** (80 of 120 events scored before
  exit). Timed runs now wait for no unread input and no trigger in flight.
  `processAllAvailable()` cannot do this here: for the same no-data-batch
  reason it never returns.

---

## 7. Running on Windows

* **winutils.** Hadoop's local filesystem shells out to `winutils.exe chmod`,
  which Apache does not ship. `tools/hadoop-windows-shim` is a 60-line
  subclass of `RawLocalFileSystem` that skips permission calls (NTFS has no
  POSIX bits to set) and rebuilds directory listing from `File.list()`. It is
  compiled with the local JDK on first use and never runs on Linux. No
  third-party binaries are downloaded.
* **Streaming checkpoints** go through `FileContext`, which bypasses that shim;
  the job selects Spark's `FileSystemBasedCheckpointFileManager` on Windows.
  Spark 4.1 moved that class to a `checkpointing` subpackage.
* **No fork.** Every task starts a fresh Python worker, so the local demo uses
  two state partitions.

---

## 8. Deployment choices and their costs

* **One Spark image for every role** (master, workers, driver, producer).
  PySpark refuses to run when driver and worker Python versions differ.
  Library versions are pinned to the host's, so the cluster computes the same
  float32 matrix.
* **HDFS in named volumes, not on `D:`.** A DataNode checks the permissions of
  its data directory, and Docker Desktop's NTFS bind mounts emulate POSIX
  permissions; named volumes were chosen up front to avoid that risk. A bind
  mount was **not** tried, so this is a precaution, not a measured failure. The
  cost is that HDFS and Kafka data live in Docker Desktop's disk image on `C:`.
* **Replication 2 with 2 DataNodes.** Every block exists on both nodes, so the
  file system survives losing either one. Replication is chosen by the client
  that writes a file, and Spark's Hadoop client never reads the cluster's
  `hdfs-site.xml`: it defaulted to 3, and `hdfs fsck` showed every
  Spark-written block as under-replicated. Spark now sets `dfs.replication`
  explicitly (`HDFS_REPLICATION` in `compose.yaml`), and existing data was
  brought to 2 with `hdfs dfs -setrep`. The NameNode's re-replication throttle
  was raised so 40,336 small blocks heal in minutes rather than hours.
* **Kafka logs on the volume.** The image writes partitions to `/tmp/kafka-logs`
  unless `KAFKA_LOG_DIRS` is set; with that default, `compose down` discarded
  every topic. Fixed, and verified by deleting and recreating the container
  (offsets survived).
* **Raw files stay small in HDFS.** The landing zone mirrors the published
  layout; the cost of 40,336 small files is measured rather than hidden.
