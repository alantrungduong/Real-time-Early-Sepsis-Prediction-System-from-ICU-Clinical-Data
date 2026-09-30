# Scalability Experiment Protocol

The experiment design for comparing the frozen single-machine Pandas/XGBoost
baseline against the future PySpark implementation.

**Nothing here has been run yet.** No 5×/10×/20× dataset has been generated. This
document exists so the comparison is designed *before* any result is seen, which
is what stops the experiment from becoming a search for a flattering number.

---

## 1. What this experiment measures

> **The experiment measures SCALABILITY, not speed.**

The question is **not** "is Spark faster than pandas?" It is:

> *At what data volume does the single-machine implementation stop being viable,
> and does the distributed implementation keep working past that point?*

### Spark is expected to be SLOWER at 1×

This must be stated up front, before results exist, so a slow 1× result is not
retrofitted into a failure narrative. At the 1× corpus (40,336 patients,
1,552,210 rows, 243 MiB) Spark will very likely lose to pandas, because it pays
costs pandas does not:

| Spark overhead | Why it costs at small scale |
|---|---|
| JVM startup + SparkSession init | Fixed seconds-to-tens-of-seconds before any work |
| Task scheduling | Per-task overhead dominates when tasks are tiny |
| Serialization (Python ↔ JVM) | `applyInPandas`/UDF boundaries copy data through Arrow |
| Shuffle | `Window.partitionBy("patient_id")` forces a shuffle pandas never pays |
| Catalyst planning | Query planning is amortised only over large inputs |

At 243 MiB the entire dataset fits comfortably in one machine's RAM. **This is
honestly medium data, not Big Data.** A pandas win at 1× is the expected,
reportable outcome — not a defect in the Spark implementation.

The interesting result is the **shape of the curve**, not any single point: where
the lines cross, and where pandas stops finishing at all.

---

## 2. Dataset scale factors

| Factor | Patients | Rows (approx) | Size (approx) | Purpose |
|---:|---:|---:|---:|---|
| **1×** | 40,336 | 1,552,210 | 243 MiB | The official corpus. The only real data. |
| **5×** | 201,680 | 7,761,050 | ~1.2 GiB | First point where single-machine memory pressure should appear |
| **10×** | 403,360 | 15,522,100 | ~2.4 GiB | Expected pandas failure region on a 24 GiB machine |
| **20×** | 806,720 | 31,044,200 | ~4.8 GiB | Distributed-only region |

### How the synthetic multiples must be built

The >1× datasets are **replicated, not simulated**. Generating fake physiology
would make the comparison meaningless.

Rules, all of which protect the invariants in
[`BIGDATA_MIGRATION_CONTRACT.md`](BIGDATA_MIGRATION_CONTRACT.md):

1. **Replicate whole patients, never rows.** A replica is a complete ICU stay.
2. **Re-key each replica uniquely.** Replica *r* of `p000001` becomes something
   like `p000001_r3`, so `(patient_id, ICULOS)` stays globally unique (§C1) and
   no patient spans a split (§C4).
3. **Do not perturb values.** Replication keeps the label distribution, the
   stay-length distribution and the Set A/B ratio identical at every scale, so a
   change in runtime is attributable to volume alone.
4. **Keep the replica factor as a column** so results can be filtered back to the
   real 1× subset for correctness checks.
5. **Never commit generated data**, and never write it under `data/raw/` — that
   directory holds the official corpus only. Use a scratch location.

> **Known limitation, to be stated in any write-up:** replicated patients are
> exact duplicates modulo their id. Model *quality* at 5×–20× is therefore
> meaningless — the model sees the same patients repeatedly. These scales
> measure **systems behaviour only**. Every ML metric reported in the final
> comparison must come from the 1× corpus.

---

## 3. Configurations under test

| Configuration | Description |
|---|---|
| **Pandas (baseline)** | The frozen reference: `scripts/benchmark_pandas_baseline.py`, single process |
| **PySpark local[1]** | Single executor thread — isolates framework overhead from parallelism |
| **PySpark local[*]** | All logical cores on one machine — the realistic single-node comparison |
| **PySpark cluster** | Multi-executor, if a cluster is available; otherwise reported as not run |

Run each configuration at each scale factor it can complete.

---

## 4. Metrics

Collected identically for every (configuration, scale) cell.

### Systems metrics

| Metric | Definition |
|---|---|
| **Wall time** | Seconds per stage and end-to-end. Stages match the pandas harness: raw read, Silver, Gold, feature engineering, model-matrix build, training, evaluation. |
| **Throughput** | Rows/sec per stage. The comparable number across scales. |
| **Peak memory** | Sampled process RSS for pandas; peak executor + driver memory for Spark. **Never Python object sizes.** |
| **Outcome** | `success` / `failure` / `OOM` / `timeout`. A cell that cannot finish is a *result*, not a gap. |
| **Output row count** | Must equal the expected row count at that scale — catches silent row loss. |
| **CPU utilisation** | Mean and peak, to show whether pandas is single-core-bound while Spark is not. |
| **Disk I/O** | Bytes read/written, since Spark spills where pandas does not. |

### Correctness / parity metrics

Systems numbers are worthless if the two implementations compute different
things. At **1× only**, where both configurations run on identical real data:

| Check | Requirement |
|---|---|
| Row count | Identical |
| `(patient_id, ICULOS)` key set | Identical |
| Feature values | All 415 features equal within an agreed tolerance, **row-for-row**, joined on the key (contract §C14) |
| Feature column order | Identical to `feature_schema.json` (§C7) |
| Split assignment | Both read the same frozen `holdout_v1` manifest (§C4) |
| Model metrics | AUROC / AUPRC / Utility on `holdout_v1` within tolerance |

> **A Spark result that is faster but not parity-checked is not a result.** The
> parity check is a gate on the systems comparison, not an optional extra.

---

## 5. Experimental discipline

To keep the numbers honest:

1. **Record the environment for every run** — CPU, physical/logical cores, RAM
   total *and available at start*, OS, Python, pandas, numpy, XGBoost, Spark and
   JVM versions.
2. **Report available RAM, not just total.** The Phase 0.5B baseline was measured
   on a machine with 23.34 GiB total but under 2 GiB free, which materially
   affects what is achievable. Free the machine before a definitive run.
3. **Repeat each cell at least 3 times** and report median plus spread. A single
   timing on a desktop is noise.
4. **Warm vs cold cache** — state which is being reported. The OS page cache
   makes a second read of 243 MiB dramatically faster.
5. **Fix thread counts.** XGBoost `nthread` and Spark executor cores must be
   recorded; leaving them to auto-detect makes runs incomparable across machines.
6. **Do not tune one side only.** If the Spark job is tuned (partition count,
   memory fractions), the pandas baseline's comparable knobs must be revisited
   too, or the asymmetry must be stated.
7. **Pre-register the expected outcome.** Written above: pandas wins at 1×.

---

## 6. Result format

One row per (configuration, scale, repeat), written under `reports/benchmarks/`:

```json
{
  "configuration": "pyspark_local_star",
  "scale_factor": 5,
  "repeat": 1,
  "outcome": "success",
  "dataset": {"patients": 201680, "rows": 7761050},
  "stages": [{"stage": "model_matrix_build", "seconds": 0.0, "rows_per_sec": 0.0,
              "peak_memory_gib": 0.0}],
  "total_seconds": 0.0,
  "peak_memory_gib": 0.0,
  "parity": {"checked": true, "max_abs_feature_diff": 0.0},
  "environment": {}
}
```

The 1× pandas cell is already frozen in
[`REFERENCE_BASELINE_V1.md`](REFERENCE_BASELINE_V1.md) and is the anchor every
other cell is compared against.

---

## 7. What a good outcome looks like

Any of these is a legitimate, reportable finding:

- **Pandas wins at 1×, Spark wins at 10×+.** The textbook crossover. Report where
  it crosses.
- **Pandas fails (OOM) at some scale, Spark continues.** The strongest
  scalability result, and the one this architecture is actually for.
- **Spark never wins at any tested scale.** Also a valid finding — it would mean
  the tested volumes do not justify distribution, and saying so is more useful
  than manufacturing a win.

The one unacceptable outcome is a speed claim without a parity check.

---

## 8. Prerequisites before this experiment can start

- [ ] The 1× reference baseline is frozen (`REFERENCE_BASELINE_V1.md`)
- [ ] The PySpark implementation satisfies the acceptance checklist in
      `BIGDATA_MIGRATION_CONTRACT.md`
- [ ] A parity harness compares all 415 features row-for-row at 1×
- [ ] The replica generator is written and produces key-unique patients
- [ ] A machine with the memory freed, and its state recorded
