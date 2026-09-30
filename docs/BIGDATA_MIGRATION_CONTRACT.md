# Big Data Migration Contract

> **This is not an implementation plan. It is a correctness contract.**
>
> Every invariant below holds in the Phase 0 baseline and **must still hold**
> after the migration to HDFS, PySpark, Kafka and Spark Structured Streaming. A
> Spark implementation is accepted only when it satisfies all of them.

The baseline these invariants were measured against is frozen in
[`BASELINE_BEFORE_BIGDATA.md`](BASELINE_BEFORE_BIGDATA.md).

**Why a contract rather than a plan:** the dangerous failures in this migration
are silent. Shuffled labels, a leaked future observation, or a mis-parametrised
percentile do not raise exceptions — they produce a model that trains, evaluates
and promotes normally while being wrong. Each invariant below therefore names its
failure mode and how to verify it.

---

## C1 — Unique row key

**`(patient_id, ICULOS)` uniquely identifies every observation, every training
example, and every scored prediction.**

- No two rows may share a key. A duplicate is a hard error, never a silent
  de-duplication or a "last one wins".
- `patient_id` is non-null; `ICULOS` is numeric and non-null.
- Every intermediate dataset — Bronze, Silver, Gold, fold splits, feature
  matrices, prediction outputs — must carry the key or be joinable back to it.

*Baseline:* `canonicalize_patient_frame` (`processing/feature_builder.py`).
*Tests:* `tests/test_alignment.py::test_duplicate_patient_hour_is_rejected`, `::test_missing_key_columns_are_rejected`, `::test_null_patient_id_is_rejected`, `::test_non_numeric_iculos_is_rejected`.

**Spark note.** Enforce with an explicit `StructType` (non-nullable key fields)
plus a `groupBy(key).count().filter("count > 1")` assertion in the quality gate.
Do **not** rely on `dropDuplicates`, which hides the defect.

---

## C2 — Deterministic temporal ordering

**Canonical order is `patient_id` ASC, then `ICULOS` ASC, with `ICULOS` strictly
increasing within each patient.**

Any operation whose result depends on order must state that order explicitly.

*Baseline:* `canonicalize_patient_frame` sorts and then asserts strict
per-patient monotonicity.
*Tests:* `tests/test_alignment.py::test_canonicalization_is_order_independent`, `::test_lookback_rejects_out_of_order_hours`.

**Spark note.** A Spark DataFrame is an **unordered multiset**. `sort()` followed
by any shuffle loses the ordering. Every ordering dependency must become an
explicit

```python
Window.partitionBy("patient_id").orderBy("ICULOS")
```

Partitioning by `patient_id` also guarantees a window never crosses a patient
boundary (C3, C6).

---

## C3 — No future information at time *t*

**A feature for ICU hour *t* may use only observations at hours ≤ *t*, for the
same patient.**

This applies to every feature family:

| Family | Allowed range |
|---|---|
| Rolling mean / variance / slope (w=6) | `rowsBetween(-5, 0)` |
| Delta (lag 1h) | `lag(col, 1)` |
| Expanding mean / min / max | `rowsBetween(unboundedPreceding, 0)` |
| Lookback `t-0 … t-4` | `lag(col, k)` for `k = 0..4` |
| Forward fill | last non-null at or before *t*; **never** back-fill |
| qSOFA, NEWS, `EtCO2_mask` | current row only |

**Verification pattern** (already implemented, must be kept): compute features
for a stay truncated at hour *t*; append extreme values at *t+1* and *t+2*;
recompute; assert every feature at hours ≤ *t* is bit-identical.

*Tests:* `tests/test_causal_features.py` — `test_appending_future_hours_does_not_change_earlier_features`, `test_each_feature_family_is_trailing_only`, `test_forward_fill_never_back_fills`, `test_model_input_for_hour_t_is_unchanged_by_later_hours`.

**Spark note.** `rowsBetween` is inclusive of the current row; an off-by-one
(`rowsBetween(-6, 0)` or `rangeBetween`) silently changes the feature. Never use
an unbounded *following* frame.

---

## C4 — Train/test separation at patient level

**A patient's rows appear in exactly one of train and test. Splitting is by
patient, never by row.**

Stratification is by whether a patient ever became septic
(`max(SepsisLabel) per patient`).

*Baseline:* `dags/sepsis_retraining_dag.py::cross_validate`.

**Spark note.** Split the *distinct patient id* set, then filter rows by
membership. Never `randomSplit` on the row-level DataFrame.

> **Outstanding baseline defect, carried forward:** the split seed is drawn per
> run (`secrets.randbelow`), so metrics across model versions are computed on
> different test sets. **The migration must introduce a frozen, versioned
> hold-out cohort**; until then C10's gate comparison is not statistically
> meaningful.

---

## C5 — Fold isolation

**Every fitted statistic is fitted on the training fold only, and applied
unchanged to the validation fold.**

This covers: age/gender median fallbacks, per-column means and standard
deviations, fill values, and the set of log-transformed columns.

*Baseline:* `ml_adapter.prepare_fold` calls `fit_preprocessor(train_canonical, ...)`
once and applies that single fitted object to both frames.

Folds are assigned by patient (`GroupKFold` on `patient_id`).

**Spark note.** Replace `GroupKFold` with a deterministic fold column —
`fold = abs(hash(patient_id)) % k` — computed once and persisted, so folds are
reproducible and distributable.

> **Known, accepted deviation:** fold 0's log-column *selection* is frozen for
> later folds, to keep the feature schema stable across folds. Only a binary
> per-column decision crosses the boundary; all fitted statistics remain
> per-fold. Preserve this behaviour or change it deliberately and document it.

---

## C6 — Feature/label alignment by key, never by physical row order

**This is the invariant most likely to be broken by Spark, and it breaks
silently.**

- A feature row and its label must be attached through `(patient_id, ICULOS)`.
- Never pair a bare feature matrix with a separately-extracted label array by
  position.
- Never assume a patient's rows are contiguous.

**The pre-Phase-0 failure mode, for reference.** `add_lookback` returned rows in
groupby order while callers read labels in frame order. Those agree only when
each patient's rows are contiguous:

```python
x = add_lookback(frame, ...)        # groupby order:  p1,p1,p2,p2
y = frame[label].to_numpy()         # frame order:    p1,p2,p1,p2
```

No exception, no warning — just a model trained on scrambled labels.

*Baseline fix:* `processing/model_matrix.py::build_model_matrix` returns a
`ModelMatrix` carrying `matrix`, `feature_names`, **`keys`**, and the canonical
frame; labels are read from that same frame via `.labels()`.
*Tests:* `tests/test_alignment.py::test_features_and_labels_stay_paired_by_key`, `::test_shuffled_rows_produce_the_same_matrix_as_sorted_rows`, `::test_interleaved_input_is_not_scattered_in_groupby_order`.

**Spark requirement.** Keep `patient_id`, `ICULOS` and the label as **columns on
the same row** all the way to the model, and assemble features with
`VectorAssembler`. Never materialise a matrix separately from its labels.

---

## C7 — Feature schema and ordering match the model artifact

**The 415 feature columns must be produced in exactly the order recorded in the
model's `feature_schema.json`.**

- Ordering is `[f"{column}__t-{lag}" for lag in range(hours) for column in columns]` —
  lag-major, then column.
- A mismatch is a hard error, not a reorder.
- `booster.num_features()` must equal the schema length.

*Baseline:* `evaluator.evaluate_model` raises on `feature_names != expected`;
`TeamV1Pipeline` raises on a feature-count mismatch.
*Tests:* `tests/test_training_inference_parity.py::test_feature_schema_matches_the_stored_artifact`.

> **`ICULOS` is both the row key and one of the 83 feature columns**, so it is
> log-transformed and standardized like any other feature. **Keys must always be
> read from the pre-transform frame.** Reading `ICULOS` from the transformed
> frame yields a z-scored value, not an hour number.
> *Test:* `::test_inference_reports_raw_iculos_not_the_standardized_feature`.

---

## C8 — Missing-value semantics are preserved unless deliberately versioned

Current semantics, in order:

1. Values outside `PHYSIOLOGICAL_RANGES` (Temp 20–50, O2Sat 21–100, HR 0–300) → `NaN`.
2. For `impute_columns` (`HR`, `O2Sat`, `Temp`): per-patient forward fill.
3. Leading gaps → fitted age/gender median, else clinical defaults (HR 75, Temp 37, O2Sat 98).
4. All remaining `NaN` in feature columns → the fitted train-fold **mean**.
5. `EtCO2_mask` records presence/absence of `EtCO2`.

Any change is a **new feature-schema version**, not an in-place edit.

*Tests:* `tests/test_causal_features.py::test_forward_fill_never_back_fills`.

**Spark note.** Forward fill becomes
`last(col, ignorenulls=True).over(Window.partitionBy("patient_id").orderBy("ICULOS").rowsBetween(unboundedPreceding, 0))`.
Be aware that `percentile_approx` is **not** an exact median — see C14.

---

## C9 — Threshold semantics

- The decision threshold is **selected on pooled out-of-fold predictions** by
  maximising normalized utility over 0.05→0.95 step 0.05. It is never tuned on
  the held-out test set.
- It travels **with the model** in `threshold.json` and in the manifest, so
  serving and training cannot disagree.
- Applied as `prediction = (risk_score >= threshold)`.
- Escalation tiers derive from the ratio `score / threshold`:
  **Low** < 0.6, **Watch** ≥ 0.6, **Elevated** ≥ 1.0 — from the single policy in
  `src/inference/escalation.py`. There must remain exactly one implementation.

---

## C10 — Clinical utility implementation is unchanged

**The official PhysioNet/CinC 2019 utility score is domain logic, not
infrastructure. Do not reimplement it in Spark.**

- Parameters: `dt_early=-12`, `dt_optimal=-6`, `dt_late=3`, `max_u_tp=1.0`,
  `min_u_fn=-2.0`, `u_fp=-0.05`, `u_tn=0.0`.
- Onset is recovered as `t_sepsis = argmax(labels) + 6`, inverting the dataset's
  built-in 6-hour shift.
- Normalization is `(observed − inaction) / (best − inaction)`, with `best` and
  `inaction` computed **per patient**.

**Spark requirement.** Wrap the existing numpy implementation in
`applyInPandas`, grouped by `patient_id`. This distributes it while keeping the
verified code byte-for-byte.

**Utility requires a patient's complete stay** (to locate `argmax`), so it is an
**offline** metric. It cannot be computed in the streaming path.

---

## C11 — Streaming must preserve per-patient state

A streaming implementation must maintain, per patient:

| State | Feeds | Size |
|---|---|---|
| Last non-null value per column | forward fill | 40 values |
| Previous row | `delta_lag1h` | 5 values |
| 6-hour ring buffer | rolling mean / variance / slope | 6 × 5 |
| 5-hour ring buffer | lookback `t-0 … t-4` | 5 × 83 |
| Running count + sum | expanding mean | 6 values |
| Running min / max | expanding min / max | 10 values |

Roughly 1–2 KB per patient — for a 500-bed ICU, under 1 MB total. **State size is
not the scaling problem.**

Two hard parts:

1. **Expanding statistics are the only unbounded-in-time feature.** They *are*
   O(1) in state (count+sum, running min, running max), but the current
   `groupby.expanding()` idiom **cannot be translated mechanically** — it must be
   rewritten as an incremental accumulator inside `flatMapGroupsWithState`.
2. **State eviction needs a clinical decision, not a technical one.** When does a
   patient's state expire — on ICU discharge (not present in the stream), after
   *N* silent hours, or never? Getting this wrong means either unbounded state
   growth or losing a patient's history mid-stay. **Answer this before writing
   code.**

---

## C12 — `ICULOS` is a logical sequence, not a timestamp

**`ICULOS` is an integer count of hours since ICU admission. It is not an event
time, and there is no wall-clock timestamp anywhere in the dataset.**

Consequences:

- It cannot be used for Structured Streaming watermarking or event-time windows.
- It is comparable **only within one patient**. Hour 5 of patient A and hour 5 of
  patient B are unrelated moments.
- Arithmetic on it is clinical (`t_sepsis = argmax + 6`), not temporal.

---

## C13 — Streaming may add timestamps, but must not redefine `ICULOS`

New ingestion/event-time columns (`ingested_at`, `event_time`, Kafka offsets) are
**additive**. They must not replace `ICULOS`, change its meaning, or be
substituted for it in any feature or in the utility score.

Kafka topics carrying patient hours **must be keyed by `patient_id`** — that is
what co-partitions a patient's hours into one partition and preserves their
relative order (C2). Late, duplicate and out-of-order hours need an explicit
policy: the batch validator currently just **rejects** non-monotonic `ICULOS`,
which is not a viable streaming strategy.

---

## C14 — Numerical parity must be demonstrated, not assumed

Spark's aggregates are not always the same function as pandas':

| Operation | pandas | Spark | Risk |
|---|---|---|---|
| Median (age/gender fallback) | exact | `percentile_approx` | approximate; shifts fill values |
| Skewness (log-column selection) | **unbiased** (Fisher-Pearson adjusted) | `skewness` is **biased** | can flip a column across the `> 1.0` threshold, changing which columns are log-transformed |
| Standard deviation | `.std(ddof=0)` | `stddev` is sample (ddof=1) | must use **`stddev_pop`** |
| Rolling variance | `.var()` → ddof=1 | `var_pop` vs `var_samp` | must use **`var_samp`** |
| Rolling slope | `np.polyfit` per window | must be rewritten closed-form | see below |

Each of these can silently change the model without raising anything.

**Acceptance requirement.** A parity harness must compare the pandas and Spark
feature frames **row-for-row on a fixed patient sample**, for all 415 features,
before the Spark path is trusted. `tests/test_training_inference_parity.py` is
the template: it compares actual feature vectors at `atol=0`, not predictions.

**Rolling slope.** Replace `np.polyfit`-per-row (the baseline's single largest
bottleneck) with the closed-form OLS slope over window sums — for `x = 0..n-1`:

```
slope = (n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²)
```

expressible entirely with `F.sum` window functions, **no UDF**.

---

## C15 — Model artifact and registry protocol are unchanged

The migration changes *where* artifacts live, not *what* they are.

- A registered model directory contains all 9 `REQUIRED_ARTIFACTS`; registration
  validates them before and after the copy.
- `model.json` stays portable XGBoost JSON. The loader's format allowlist
  (`xgboost_json`, `xgboost_ubj`) must remain.
- `artifacts/current_model.json` remains the single handoff between training and
  serving, swapped atomically.
- **Registration ≠ promotion.** A challenger is always registered; it serves only
  after clearing the performance gate. Rejected challengers are preserved.
- Rollback targets only an already registered, artifact-complete version.

*Tests:* `tests/test_promotion.py`, `tests/test_rollback.py`.

> `ModelLoader` caches on manifest **mtime**. That does not work over HDFS or
> object storage — switch to version-string comparison during Phase 1.

---

## C16 — Training and serving must produce identical feature vectors

**Same patient history + same artifact ⇒ same model input vector.**

Today this is *structural*: training, evaluation and inference all call
`build_model_matrix`, so skew is impossible. **A Spark or streaming
implementation creates a second, independent implementation of every feature —
at which point skew becomes possible for the first time.**

**Acceptance requirement.** Replay a batch file through the streaming path and
assert **feature-level** equality against the batch path. Comparing predictions
is not sufficient: two different feature vectors can produce similar scores and
still be wrong.

*Baseline test:* `tests/test_training_inference_parity.py::test_training_and_inference_build_identical_feature_vectors` (exact, `atol=0`).

---

## Acceptance checklist

A PySpark implementation is accepted when:

- [ ] C1 — duplicate `(patient_id, ICULOS)` raises; key fields non-nullable in the schema
- [ ] C2 — every order-dependent operation uses an explicit `Window.partitionBy("patient_id").orderBy("ICULOS")`
- [ ] C3 — the truncate/extend/recompute test passes on the Spark path
- [ ] C4 — splits are by distinct patient id; **a frozen versioned hold-out exists**
- [ ] C5 — fitted statistics come from the training fold only
- [ ] C6 — features and labels travel as columns on one row; no positional pairing
- [ ] C7 — feature order matches `feature_schema.json`; mismatch raises
- [ ] C8 — missing-value semantics unchanged, or a new schema version is issued
- [ ] C9 — threshold ships with the model; one escalation implementation
- [ ] C10 — the utility scorer is reused via `applyInPandas`, not reimplemented
- [ ] C11 — per-patient streaming state covers all six items; eviction policy decided
- [ ] C12/C13 — `ICULOS` semantics unchanged; Kafka keyed by `patient_id`
- [ ] C14 — **parity harness green for all 415 features** on a fixed sample
- [ ] C15 — registry protocol, gate and rollback still hold
- [ ] C16 — streaming vs batch feature-level parity test green
