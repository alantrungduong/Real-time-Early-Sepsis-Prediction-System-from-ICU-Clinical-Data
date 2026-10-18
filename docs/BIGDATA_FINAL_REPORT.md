# Final report — Real-time Big Data Pipeline for Early Sepsis Warning

**Research prototype. Not a clinical diagnostic tool.** Scores come from a
model trained on the retrospective PhysioNet/CinC 2019 corpus and are replayed
as a simulated bedside feed.

Every number in this report is read from a measured artifact in
[`reports/bigdata/`](../reports/bigdata/). The benchmark tables are generated
from those files by `scripts/bigdata/summarize_benchmarks.py`
([`benchmark_summary.md`](../reports/bigdata/benchmark_summary.md)). Nothing
was estimated where it could be measured; the one extrapolation, in §5.5, is
labelled as one.

Architecture: [`BIGDATA_ARCHITECTURE.md`](BIGDATA_ARCHITECTURE.md) ·
How to run it: [`RUNBOOK_BIGDATA.md`](RUNBOOK_BIGDATA.md) ·
The frozen reference: [`REFERENCE_BASELINE_V1.md`](REFERENCE_BASELINE_V1.md)

---

## 1. Outcome

| Requirement | Status | Evidence |
|---|---|---|
| PySpark batch ETL, Bronze / Silver / Gold | **Done** | full corpus in 359.7 s local, 444.0 s on the cluster |
| `(patient_id, ICULOS)` unique and ordered | **Done, enforced** | Silver fails the run on any violation; 0 on the corpus |
| Pandas ↔ PySpark parity, family by family | **Done** | full hold-out: probabilities bit-identical; see §3.1 |
| Frozen model integrated into Spark | **Done, inference only** | hold-out metrics reproduced exactly (local) |
| HDFS + Spark standalone cluster in Docker | **Done** | 2 worker executors ran all tasks; driver ran 0 |
| Kafka → Structured Streaming → scores → alerts | **Done** | 4,993 streamed hours = batch, bit-identical, across a restart |
| Dashboard | **Done** | Streamlit page *Real-time pipeline*; renders on cluster output |
| Benchmarks 1x / 5x / 10x / 20x | **Done** | §5; Pandas measured at 1x and 5x |
| No retraining, no promotion, `holdout_v1` untouched | **Held** | `current_model.json` still `v1 / sepsyd`; split digest verified on every load |

---

## 2. What was built

```
PhysioNet PSV ─► HDFS landing ─► Bronze ─► Silver ─► Gold features (415) ─► Gold predictions
                                   Spark batch: driver + 2 worker executors

Bedside replay ─► Kafka icu.vitals ─► Structured Streaming (per-patient state, HDFS checkpoints)
                                     ─► Silver accepted events ─► Gold scores ─► alerts
                                                                               ├─► Kafka sepsis.alerts
                                                                               └─► serving Parquet ─► Streamlit
```

Spark 4.1.3, HDFS 3.4.1 (1 NameNode, 2 DataNodes), Kafka 3.9.1 (KRaft), all in
`docker/compose.yaml`. The same code runs on a laptop with `local[*]` and the
local filesystem. Details and the reasoning behind each choice are in the
architecture document.

---

## 3. Correctness

### 3.1 Pandas ↔ PySpark parity over the full hold-out

`reports/bigdata/parity_holdout.json` — 8,067 patients, 313,783 patient-hours.
Both implementations run over the same raw files; every comparison is keyed by
`(patient_id, ICULOS)` and the keys are checked identical first.

| Family | Null-mask mismatches | Max relative difference |
|---|---:|---:|
| Silver values (40 columns) | 0 | **0** |
| Imputed vitals | 0 | **0** |
| Moving mean / var / slope (w = 6) | 0 | 4.3 × 10⁻¹¹ |
| Delta | 0 | **0** |
| qSOFA + NEWS | 0 | **0** |
| Expanding mean / min / max | 0 | 3.3 × 10⁻¹⁵ |
| EtCO2 mask | 0 | **0** |
| Standardized 83 columns | 0 | 1.4 × 10⁻¹¹ |
| **415-wide float32 matrix** | — | **5 of 130,219,945 cells differ**, each by ≤ 2.3 × 10⁻¹³ |
| **Probabilities** | — | **0 of 313,783 differ** · 0 label disagreements |

The non-zero rows are rolling and expanding sums: Pandas accumulates them with a
compensated online algorithm, Spark re-sums each frame, so they agree to
rounding rather than bit-for-bit. After the cast to float32, five cells holding
values near zero land one float32 ulp apart. None of them changes a single
probability.

The Stage A commit message (`7ec6b3c`) and an earlier README said the 415-wide
matrix was bit-identical. That held on the 145-patient test sample, not on the
full hold-out; the figures above are the correct statement, and the README has
been corrected.

The test suite (`tests/test_spark_parity.py`, 15 tests) re-checks parity on
every run over ~140 real patients chosen to include the shortest and longest
stays, septic patients and both hospitals, plus synthetic edge cases: one-row
and two-row stays, SBP/Resp never measured, Age missing, and physiologically
impossible values that must be kept. It also shows the Spark features do not
depend on input file order.

### 3.2 The frozen hold-out metrics, reproduced

Scoring the hold-out with the frozen `reference_baseline_v1` model at its
frozen threshold (0.45). Nothing is tuned.

| | AUROC | AUPRC | Utility |
|---|---|---|---|
| Frozen (Pandas, 2026-10-01) | 0.828629060262 | 0.114861310114 | 0.392626674159 |
| Spark `local[*]`, Windows | identical | identical | identical |
| Spark cluster, Linux | +2.9 × 10⁻¹⁰ | +7.4 × 10⁻¹² | identical |

Local: `abs_diff = 0.0` for all nine of AUROC / AUPRC / Utility × Full / SetA /
SetB (`spark_local_1x.json`).

Cluster: the confusion matrix and Utility are identical on every cohort, so
every thresholded decision is the same. AUROC/AUPRC differ by at most
3.8 × 10⁻⁹. Root cause, from `cross_platform_numeric.json`:

1. The 415-feature vectors are **bit-identical across platforms** — 0 of
   1,552,210 rows differ between the Windows and the Linux run.
2. XGBoost margins are identical (0 of 200 sampled rows).
3. **numpy 2.3.5's float32 `exp` differs between its Windows and Linux builds**:
   on 200,001 identical margins, 33,014 sigmoid outputs differ, by at most
   1.2 × 10⁻⁷ (~1–2 ulp). AUROC/AUPRC rank probabilities, so near-ties reorder.

This was documented rather than "fixed". Changing the shared `sigmoid` would
change the frozen model's outputs on Windows as well, and break the exact
reproduction above.

### 3.3 Streaming equals batch

`verify_stream_vs_batch.py` compares every streamed patient-hour with the batch
Gold prediction for the same hour.

| Run | Patients | Patient-hours | Scored twice | Bit-identical to batch | Disagreements |
|---|---:|---:|---:|---:|---:|
| Local demo (directory source) | 10 | 120 | 0 | 120 / 120 | 0 |
| Cluster, Kafka, with a restart | 140 | 4,993 | 0 | **4,993 / 4,993** | 0 |

The cluster run had two phases (`stream_cluster_phase{1,2}.json`):

* **Phase 1.** 100 hold-out patients replayed: 3,731 events, including 73
  injected duplicates. 3,658 patient-hours scored, 106 alerts.
* **Phase 2.** While the job was **stopped**, 40 new patients were produced,
  plus every event of 5 patients already scored (1,578 events). The restarted
  job resumed at the checkpointed Kafka offsets (batch 12) and restored state
  for 100 patients (140 afterwards). It scored the 1,335 new hours and dropped
  every re-sent one.
* Kafka holds 5,309 events in `icu.vitals` and 152 alerts in `sepsis.alerts`
  (= 106 + 46; none duplicated).

Limit of this evidence: the late-event path was **not** exercised on the
cluster. The producer's swapped hours arrived 2 s apart and fell into one 5 s
micro-batch, where state re-orders them. That path is covered by
`test_late_event_is_scored_correctly_and_flagged` only.

### 3.4 What "parity" means here

This is **feature and prediction parity of a frozen model**, not retraining.
The Spark pipeline computes the model's inputs and applies the already-trained
booster. No model was fitted, tuned, re-thresholded or promoted in Phase 1.

The Sepsyd comparison in the frozen baseline is contaminated: the served Sepsyd
model was very likely trained on these hold-out patients. It is not used
anywhere here as a benchmark of generalisation.

---

## 4. Distributed execution — evidence, not configuration

| Claim | Evidence (Spark REST API / `hdfs fsck`) |
|---|---|
| Batch work ran on the workers | `spark_cluster_1x.json`: executor 0 (172.19.0.7) 115 tasks, executor 1 (172.19.0.6) 111 tasks, driver **0** |
| Streaming ran on the workers | phase 1: 609 worker tasks, phase 2: 227, driver **0** in both |
| Storage is distributed | a 255 MB file's two 128 MB blocks were placed on different DataNodes (172.19.0.5, 172.19.0.4) |
| Two DataNodes live | `hdfs dfsadmin -report`: `Live datanodes (2)` |

The local `local[*]` runs report `0 worker executors`, so a local result can
never be passed off as a distributed one.

---

## 5. Performance

### 5.1 Method

* **Same workload for every engine:** Silver patient-hours → 415 frozen
  features → frozen XGBoost → probabilities. No training, no disk sink.
* **Pandas** is the frozen code (`build_model_matrix` + booster) in one Python
  process, over chunks of 2,000 patients. The whole corpus at once does not fit
  this machine's RAM. It is one process but not one thread: XGBoost predicts
  with all cores by default.
* **Spark local** is `local[*]` (12 hardware threads) on the same laptop with
  the Docker VM stopped. **Spark cluster** is 2 workers × 2 cores × 2 GB in
  Docker on the same laptop: one-third of the cores, sharing one machine.
* **Scale k** is the corpus repeated k times with distinct patient ids:
  **replicated data, not independent clinical data.** It measures data volume
  and says nothing about model quality.
* **Memory** is peak RSS summed over the process tree of the driver's machine
  or container. On the cluster that is the driver only; executors were capped
  at 1,600 MB each.
* **Host CPU-seconds** are machine-wide (they include background processes);
  read them as an upper bound.
* Hardware: AMD Ryzen 5 5500U (6 cores / 12 threads), 23.3 GiB RAM, Windows 11,
  NVMe. One run per configuration, so there are no error bars.

### 5.2 Results

| Engine | Scale | Rows | Seconds | Rows/s | Peak RSS (GiB) | Host CPU-s |
|---|---:|---:|---:|---:|---:|---:|
| Pandas (frozen code, 1 process) | 1x | 1,552,210 | 368.8 | 4,209 | 1.23 | 1,447 |
| Pandas (frozen code, 1 process) | 5x | 7,761,050 | 1,697.4 | 4,572 | 1.23 | 5,241 |
| Spark cluster (2 workers x 2 cores) | 1x | 1,552,210 | 110.9 | 13,995 | 0.80 | 972 |
| Spark cluster (2 workers x 2 cores) | 5x | 7,761,050 | 330.8 | 23,463 | 0.83 | 1,751 |
| Spark cluster (2 workers x 2 cores) | 10x | 15,522,100 | 628.9 | 24,680 | 0.93 | 3,376 |
| Spark local[*] (12 threads, host) | 1x | 1,552,210 | 91.2 | 17,026 | 6.23 | 913 |
| Spark local[*] (12 threads, host) | 5x | 7,761,050 | 212.8 | 36,468 | 9.82 | 2,163 |
| Spark local[*] (12 threads, host) | 10x | 15,522,100 | 317.5 | 48,887 | 10.08 | 3,230 |
| Spark local[*] (12 threads, host) | 20x | 31,044,200 | 568.4 | 54,616 | 10.22 | 6,397 |

Speed-up where both engines were measured:

| Scale | Pandas (s) | Spark local (s) | Spark cluster (s) | Local vs Pandas | Cluster vs Pandas |
|---:|---:|---:|---:|---:|---:|
| 1x | 368.8 | 91.2 | 110.9 | **4.0× faster** | **3.3× faster** |
| 5x | 1,697.4 | 212.8 | 330.8 | **8.0× faster** | **5.1× faster** |

![Scaling](../reports/bigdata/benchmark_scaling.png)

### 5.3 Reading the numbers

**Spark is faster than the frozen Pandas pipeline on this workload, and the gap
grows with data.** At 1x Spark local finishes in 91.2 s against Pandas'
368.8 s (4.0×). At 5x it is 212.8 s against
1,697.4 s (8.0×).

**Pandas scales linearly, and that was measured rather than assumed.** Its throughput
stays flat (4,209 → 4,572 rows/s from 1x to
5x), so time grows with the data: 5× the rows took 4.6× as long.
*Extrapolation, not measured:* at that rate 20x would take about
1.9 h, against 9.5 min for Spark local.

**Spark's throughput rises, then saturates.** Local goes from 17,026 rows/s
at 1x to 48,887 at 10x and 54,616 at 20x. Fixed costs
(JVM start, plan construction, broadcasting the model, Python worker start-up) are paid once and
spread over more rows, until the 12 hardware threads are busy. The 4-core cluster saturates
earlier: 23,463 rows/s at 5x and 24,680 at 10x.

**Spark also does more work per CPU-second at scale.** Rows per host CPU-second: Pandas
1,072 (1x) and 1,481 (5x); Spark local 1,700 (1x) rising
to 4,853 (20x). The JVM evaluates all window aggregates for a patient in one sorted
pass, while the frozen Pandas code runs one `groupby().transform(lambda …)` per feature column.
Host CPU-seconds are machine-wide, so treat these ratios as approximate.

**Spark pays in memory.** Pandas, chunked, holds 1.23 GiB at any
scale. Spark local peaks at 6.23 GiB at 1x and levels off at
~10 GiB from 5x to 20x: it streams partitions and spills instead
of growing with the data, but its floor is several times higher.

**The cluster is slower than local on this laptop, and that is expected.** It has 4 executor
cores to local's 12 threads, runs inside a VM, and reads its input through HDFS. Its job here is
to show that the work really is distributed (§4), not to beat a bigger machine.

**What this comparison does not show.** The Pandas side is the frozen reference code, not an
optimised single-machine implementation. A purpose-built vectorised NumPy path would narrow the
gap: the single-patient builder written for streaming runs the same features at ~60 ms per
patient. The claim is narrower: *for this pipeline as specified, the Spark port is faster,
scales sub-linearly up to the core count, and keeps memory bounded*, measured on one machine
with one run per point.

### 5.4 Full pipeline by stage (1x)

| Stage | Spark local (s) | Spark cluster (s) | Note |
|---|---:|---:|---|
| Bronze ingest | 57.9 | 131.0 | cluster reads 40,336 small files through HDFS RPCs |
| Silver transform + validation | 107.0 | 63.6 | |
| Gold features (415) | 86.2 | 158.4 | 12 local threads vs 4 executor cores |
| Gold inference | 40.9 | 29.0 | Linux executors fork Python workers; Windows cannot |
| Hold-out evaluation | 65.9 | 61.0 | driver-side Python utility metric |
| **Total** | **359.7** | **444.0** | |

### 5.5 The small-files problem, measured

`hdfs_small_files.json`. The same 255,057,613 bytes:

| Ingest | Seconds | HDFS blocks |
|---|---:|---:|
| 40,336 files (one per patient, ~6.3 KB each) | **956.2** | 40,336 |
| 1 file | **5.4** | 2 |

That is **177× slower** purely because of the file count: each file costs a
NameNode create/complete round trip, a block allocation and a DataNode
pipeline. The same cost shows up again when Spark reads the landing zone
(Bronze takes 131 s on the cluster vs 58 s locally). Bronze compacts the corpus
into Parquet once, so no later zone reads the small files again. A production
feed should land batched files, not one file per patient.

### 5.6 Streaming

| | Local demo (Windows) | Cluster (Kafka) |
|---|---|---|
| Events / patients | 128 / 10 | 5,309 / 140 |
| Micro-batch trigger | 3 s | 5 s |
| Ingest → score p50, per batch | 4.6 – 9.4 s | 11.8 – 21.8 s (phase 1) |
| Producer rate | — | 37 events/s |

Ingest→score is measured from the Kafka append timestamp to the moment the
executor scores the row. It includes waiting for the next trigger. In phase 2
the p50 was 55.7 s because the events had been waiting in Kafka while the job
was stopped — that is recovery, not latency.

These latencies suit hourly ICU vitals, where a new observation arrives every
60 minutes. They would not suit waveform-rate data. The main cost is that each
update recomputes the patient's full history in Pandas (~60 ms per patient on
this laptop), which keeps the result exact. Incremental features would be
faster, but expanding features (running mean/min/max since admission) cannot
be made both incremental and bit-exact without a different accumulation order.

---

## 6. Limitations and blockers

* **One laptop.** The "cluster" is five containers on one machine with 4
  executor cores. It demonstrates distribution — HDFS blocks on two DataNodes,
  tasks on two executors — but it cannot demonstrate speed-up from more
  hardware. The local `local[*]` runs, with 3× the cores, are faster.
* **HDFS lives in Docker Desktop's disk image on `C:`.** Bind-mounting NTFS
  into the DataNodes did not pass their directory-permission check.
* **Windows needs a filesystem shim** (`tools/hadoop-windows-shim`, our own
  code) and runs the Python workers without fork, which costs latency in local
  streaming. Neither applies inside Docker.
* **Cross-platform float32 `exp`** differs by ~1 ulp (§3.2). Decisions are
  unaffected; AUROC/AUPRC move in the ninth decimal.
* **The late-event path** is unit-tested, not exercised on the cluster (§3.3).
* **The parity test asserts a bit-identical matrix on its sample.** It passes,
  but the full hold-out has 5 cells off by one ulp (§3.1). The sample is fixed,
  so the test is deterministic; it is not a guarantee for arbitrary data.
* **Single runs.** No repeated measurements, so the timing tables carry no
  variance. Background processes were not controlled beyond stopping Docker for
  the local runs.
* **Not pushed.** All work is committed locally on branch `phase1-bigdata`.
  Pushing `main` to `origin` was refused earlier with HTTP 403: the
  authenticated GitHub account has no write access to the repository.

---

## 7. Reproducing this report

```bash
pytest tests/                                                    # 176 passed, 3 skipped (Airflow SDK absent)
python scripts/bigdata/run_batch_pipeline.py --label spark_local_1x
python scripts/bigdata/parity_report.py --split holdout
python scripts/bigdata/benchmark_scaling.py --engine pandas --scales 1 --label scaling_pandas_1x
python scripts/bigdata/benchmark_scaling.py --engine spark --scales 1,5,10,20 --label scaling_spark_local
python scripts/bigdata/summarize_benchmarks.py
```

The cluster, HDFS, Kafka and dashboard steps are in
[`RUNBOOK_BIGDATA.md`](RUNBOOK_BIGDATA.md).
