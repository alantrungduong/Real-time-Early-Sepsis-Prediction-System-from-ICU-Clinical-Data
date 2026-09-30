# Baseline Before Big Data Migration

> **This document freezes the reference behaviour before the Pandas → PySpark
> and local filesystem → distributed storage migration.**

Everything below describes the system as it actually is after Phase 0
(baseline stabilization), verified against source and by execution. Where a fact
could not be verified it is labelled explicitly.

---

## 1. Git starting point

| | |
|---|---|
| Branch | `main` |
| Starting commit | `d55a6102c2c75c744203f54c1c0e6c241451b041` |
| Preceding audit | [`BIGDATA_SEPSIS_CODEBASE_AUDIT.md`](../BIGDATA_SEPSIS_CODEBASE_AUDIT.md) |
| Phase 0 scope | Alignment, causality, parity, promotion gate, rollback, verified doc/config drift |

Phase 0 added **no** Big Data technology: no Spark, PySpark, Kafka, Hadoop/HDFS,
or Docker infrastructure.

---

## 2. Current architecture

Two loops joined by exactly one file, `artifacts/current_model.json`.

```
BATCH (Airflow DAG: dags/sepsis_retraining_dag.py)

  data/incoming/  ──▶ bronze ──▶ silver (parquet) ──▶ quality gate ──▶ gold (parquet)
                                                                          │
                              cross_validate ──▶ train ──▶ evaluate ──▶ register_candidate
                                                                          │
                                                              promote_candidate
                                                       (performance gate decides)
                                                                          │
                                               artifacts/current_model.json
                                                                          │
ONLINE (Streamlit / CLI)                                                  │
  upload ──▶ validate ──▶ ModelLoader ──▶ PIPELINE_REGISTRY{sepsyd|team_v1}
         ──▶ per-ICU-hour risk ──▶ escalation tier ──▶ chart + LLM narrative
         ──▶ logs/predictions/<date>.jsonl ──▶ model monitoring page
```

Storage is the local filesystem throughout. Silver and Gold are Parquet
(pyarrow). There is no network boundary anywhere in the system; the UI imports
the inference package in-process.

### DAG task sequence (10 tasks, linear)

```
validate_bootstrap_assets → detect_new_batch → bronze → silver → quality
  → gold → cross_validate → train → evaluate → register_candidate → promote_candidate
```

`register_candidate` and `promote_candidate` were a single
`register_and_promote` task before Phase 0. Splitting them is what makes
"registered" and "serving" different states.

---

## 3. Active served model

| Field | Value |
|---|---|
| `model_version` | `v1` |
| `pipeline` | `sepsyd` |
| `threshold` | `0.5` |
| `model_format` | `xgboost_json` |
| `dataset_version` | `physionet2019` |
| Artifact directory | `artifacts/models/v1/` |

**Phase 0 did not change this pointer.** The served model remains the vendored
Sepsyd CinC 2019 baseline converted to portable XGBoost JSON, *not* a model
produced by the retraining DAG.

`artifacts/models/v1/` contains only `model.json`, `preprocessor.json` and
`feature_config.json` — 3 of the 9 artifacts in `REQUIRED_ARTIFACTS`. This is the
documented bootstrap layout, and it confirms **the DAG has never promoted a model
in this repository.**

### The two inference pipelines

| Pipeline | Source | Status |
|---|---|---|
| `sepsyd` | `src/inference/pipelines/sepsyd.py`, port of `vendor/sepsyd_original/get_sepsis_score.py` | Currently serving. Scores incrementally, O(T²) in stay length. Emits probabilities directly. |
| `team_v1` | `src/inference/pipelines/team_v1.py` | Produced by the DAG. Vectorised single pass. Emits margins, so `sigmoid` is applied. Exercised by tests; never promoted on real data here. |

Dispatch is by the `pipeline` field in the manifest
(`src/inference/predictor.py:PIPELINE_REGISTRY`).

---

## 4. Training pipeline

| Aspect | Value | Source |
|---|---|---|
| Algorithm | `xgboost.train` → `Booster` (not the sklearn wrapper) | `training/trainer.py` |
| Objective | Custom weighted log-loss, `positive_weight = 40.0` | `training/objectives.py` |
| Hyperparameter search | Manual 3-candidate grid | `configs/retraining.yaml` |
| Search CV | `GroupKFold(3)` on `patient_id` | `training/cv_search.py` |
| Finalization CV | `GroupKFold(10)` on `patient_id` | `configs/retraining.yaml` |
| Model selection | `max` by `(mean_auprc, mean_utility)` | `cv_search.run_training_workflow` |
| Early stopping | 20 rounds on validation AUPRC (search only) | `cv_search.run_group_cv` |
| Final fit rounds | `mean(best_iteration) + 1`, no early stopping | `trainer.train_final_model` |
| Threshold | Sweep 0.05→0.95 step 0.05, maximise normalized utility on pooled OOF | `training/utility.py` |
| Calibration | **None** — see §16 | — |

### Train/test split

Patient-level, stratified by whether a patient ever became septic
(`dags/sepsis_retraining_dag.py:cross_validate`). `test_size = 0.2`.

> **Known limitation, unchanged in Phase 0:** the split seed is drawn per run via
> `secrets.randbelow(2**32)`. Runs are therefore not reproducible, and metrics
> from two model versions are computed on **different test sets**. The seed *is*
> recorded in `split_metadata.json`, so a run is auditable after the fact. See
> §16.

---

## 5. Dataset assumptions

| Assumption | Detail |
|---|---|
| Source | PhysioNet/CinC Challenge 2019, DOI `10.13026/v64v-d857` |
| Full corpus | 40,336 patients (Set A 20,336 + Set B 20,000) — *documented, not verified here* |
| Estimated rows | ≈1.5–1.6 M — **inferred**, never measured in this repo |
| File format | One `.psv` per patient, pipe-delimited; `.csv` and `.zip` accepted on ingest |
| Row semantics | One row = one ICU hour |
| Columns | 41 = 40 clinical + `SepsisLabel` |
| Patient id | **Not a column** — derived from the filename stem, validated against `^p[0-9]{6}$` |
| Time | `ICULOS`, integer hours since ICU admission. **No wall-clock timestamp exists anywhere in the data.** |
| Cohort | `classify_source` returns the constant `"all"`; Set A/B are not distinguished |
| In repository | 3 sample patients only (126 rows). **All three have `SepsisLabel = 0` for every hour** (verified). |

---

## 6. Feature count

Verified by execution against `data/raw/training_setA/p000001.psv`:

```
raw .psv                      41 columns  (40 clinical + SepsisLabel)
+ patient_id, source          43
after feature engineering     86          (43 engineered columns added)
model feature columns         83          (excludes patient_id, source, SepsisLabel)
after add_lookback(hours=5)  415          ← final model input width
```

The 43 engineered columns, over the 5 vitals `HR, O2Sat, Temp, SBP, Resp`:

| Group | Count | Names |
|---|---|---|
| Moving window (w=6) | 15 | `{v}_moving_{mean,var,slope}_w6` |
| Delta (lag 1h) | 5 | `{v}_delta_lag1h` |
| Expanding | 15 | `{v}_expanding_{mean,min,max}` |
| qSOFA | 1 | `partial_qSOFA` |
| NEWS | 6 | `NEWS` + 5 components |
| Missingness mask | 1 | `EtCO2_mask` |

> `ICULOS` is **both the row key and a model feature** — it is one of the 83
> feature columns and is therefore log-transformed/standardized like any other.
> Keys must always be read from the pre-transform frame. This is enforced in
> `ModelMatrix`, and regression-tested by
> `test_inference_reports_raw_iculos_not_the_standardized_feature`.

---

## 7. Lookback size

`lookback_hours: 5`, `lookback_padding: 0.0` (`configs/retraining.yaml`).

Row *t* carries `{column}__t-0 … {column}__t-4`, i.e. the current hour plus the
four preceding hours **of the same patient**. Hours before admission are padded.
Lags never cross a patient boundary.

---

## 8. Model type

XGBoost `Booster`, serialized as **portable XGBoost JSON** (`booster.save_model`).
The loader allowlists `{xgboost_json, xgboost_ubj}` and refuses anything else, so
a manifest cannot select an arbitrary deserializer.

Because training uses a custom objective, the booster emits **raw margins**.
`team_v1` applies `sigmoid` (`src/shared/math.py`); `sepsyd` does not, because the
vendored model was trained with a standard objective and already returns
probabilities.

---

## 9. Clinical target semantics

- One prediction = **P(SepsisLabel = 1) at one specific patient-hour**, using only
  data up to and including that hour.
- `SepsisLabel` in PhysioNet 2019 is already shifted so it turns 1 **six hours
  before** clinical onset `t_sepsis`.
- **The repository never constructs or shifts the label.** Verified: there is no
  `.shift()` call anywhere in the codebase. The label is consumed verbatim.
- The 6-hour offset is re-derived in exactly one place — the utility scorer:
  `t_sepsis = argmax(labels) - dt_optimal = argmax(labels) + 6`
  (`training/utility.py`).
- Utility parameters match the official Challenge scoring: `dt_early=-12`,
  `dt_optimal=-6`, `dt_late=3`, `max_u_tp=1.0`, `min_u_fn=-2.0`, `u_fp=-0.05`,
  `u_tn=0.0`.
- Risk tiers, from the single policy in `src/inference/escalation.py`:
  `ratio = score / threshold`; **Low** < 0.6, **Watch** ≥ 0.6, **Elevated** ≥ 1.0.

**Phase 0 changed none of this.**

---

## 10. Patient/time key invariant

> **`(patient_id, ICULOS)` is the canonical row key. Features are aligned to
> labels by that key, never by physical DataFrame row order.**

This is the central outcome of Phase 0. Canonical order is `patient_id`
ascending, then `ICULOS` ascending.

`canonicalize_patient_frame` (`processing/feature_builder.py`) enforces, and
fails loudly on violation:

| Check | Failure |
|---|---|
| Both key columns present | `AlignmentError: Frame is missing canonical key columns` |
| `patient_id` non-null | `AlignmentError: patient_id contains missing values` |
| `ICULOS` numeric and non-null | `AlignmentError: ICULOS contains non-numeric or missing values` |
| `(patient_id, ICULOS)` unique | `AlignmentError: Duplicate (patient_id, ICULOS) rows are not allowed` |
| `ICULOS` strictly increasing within patient after sorting | `AlignmentError: ICULOS is not strictly increasing within every patient` |

### What was wrong before

`add_lookback` built its output by `np.vstack`-ing per-patient blocks, so rows
came back in **groupby order**, while callers read labels in **frame order**:

```python
x_train = add_lookback(train, ...)          # groupby order
y_train = train[label].to_numpy()           # frame order
```

Those two orders agree only when each patient's rows are contiguous. For
interleaved input they disagree and every feature row is paired with the wrong
label — silently, with no exception. It was dormant only because
`gold_pipeline.py` happened to sort. Any Spark `repartition`, `groupBy`, `join`
or shuffle would have activated it.

### How it is fixed

1. **`add_lookback` is position-preserving.** Each patient's block is written
   back to its original row positions (`groupby(...).indices`), so row *i* of the
   matrix is always row *i* of the input frame.
2. **`ICULOS` ordering is verified** inside `add_lookback` when the column is
   present, so a lag cannot silently mean something other than "the previous ICU
   hour".
3. **One shared builder.** `processing/model_matrix.py::build_model_matrix`
   canonicalizes, preprocesses, expands the lookback and returns a `ModelMatrix`
   carrying the matrix, the feature names, **the row keys**, and the canonical
   frame. Labels come from `ModelMatrix.labels()` — the same canonical frame the
   features came from.
4. **Index preservation is asserted**, not assumed: preprocessing is index-aligned
   throughout, so an unchanged index proves no row was reordered, added or
   dropped.
5. **Out-of-fold predictions are scattered by verified key.** `cv_search`
   canonicalizes once, then asserts `prepared["valid_keys"]` equals the canonical
   frame's keys at `valid_index` before writing `oof[valid_index]`.

Call sites now routed through `build_model_matrix`: `training/ml_adapter.py`,
`training/trainer.py`, `training/evaluator.py`, `inference/pipelines/team_v1.py`.

---

## 11. Test status

Measured on Python 3.13.9, pytest 8.4.2, xgboost 3.2.0, pandas 2.3.3, numpy 2.3.5.

| | Before Phase 0 | After Phase 0 |
|---|---|---|
| Passed | 25 | **83** |
| Failed | 1 | **0** |
| Skipped | 0 | 3 |
| Uncollectable modules | 1 (`test_dag.py`) | 0 |
| Runtime | 7.3 s | ~18 s |

Two pre-existing problems were fixed:

- **`test_dag.py` could not be collected** without Airflow installed:
  `version("apache-airflow")` ran at import time, before `skipif` could apply.
  It now degrades to a skip, so the source-level topology test still runs.
- **`test_registry.py` failed on Windows.** `_manifest_path` fell back to
  `str(resolved)` for paths outside `PROJECT_ROOT`, producing backslashes. It now
  returns `as_posix()`, which also makes manifests portable across platforms.

The 3 skips are the Airflow `DagBag` tests, which need `apache-airflow`
installed. They are not failures.

---

## 12. New regression tests

| File | Tests | Covers |
|---|---|---|
| `tests/test_alignment.py` | 18 | Cases A–F: contiguous, interleaved, shuffled, multi-hour lookback, key↔feature↔label pairing, duplicate-key rejection. Includes a test that reproduces the pre-fix failure mode. |
| `tests/test_causal_features.py` | 15 | No future information at time *t*: whole feature set, each family individually, forward fill, lookback, and an end-to-end "truncate, extend with extreme values, recompute" check. |
| `tests/test_training_inference_parity.py` | 5 | Training vs inference **feature vectors** compared exactly (`atol=0`), stored feature schema, score equality, order independence, raw-vs-standardized `ICULOS`. |
| `tests/test_promotion.py` | 6 | Bootstrap promotion, regressed challenger rejected and preserved, improved challenger promoted, within-tolerance promoted, `decide_promotion` is side-effect free. |
| `tests/test_rollback.py` | 8 | Pointer switch, artifact preservation, unregistered/incomplete refusal, no-op rollback, logging, champion lookup. |
| `tests/test_performance_gate.py` | +5 | No-champion bootstrap, missing candidate metrics, missing scope, **the real shipped config**, documented defaults. |

### Specific invariants now locked in

- Shuffling input rows changes **no** model input value (`test_shuffled_rows_produce_the_same_matrix_as_sorted_rows`, and the same under the real config).
- Appending extreme values at *t+1*, *t+2* changes **no** feature at hour ≤ *t* (`test_model_input_for_hour_t_is_unchanged_by_later_hours`).
- Forward fill never back-fills (`test_forward_fill_never_back_fills`).
- Training and inference produce byte-identical feature vectors for the same patient-hour (`test_training_and_inference_build_identical_feature_vectors`).
- A duplicate `(patient_id, ICULOS)` raises instead of training silently.

---

## 13. Performance gate behaviour

**Before Phase 0:** `src/pipelines/validation/performance_gate.py` existed and had
passing tests, but was **never imported by the DAG**, and
`configs/retraining.yaml` had **no `performance_gate` section** — so calling it
with the real config would have raised `KeyError`. Its tests passed only against
a local stub config. The file's existence created a false impression that
promotion was guarded.

**After Phase 0:**

```yaml
performance_gate:
  max_auprc_drop: 0.005
  max_utility_drop: 0.01
  scopes: ["Full"]
```

- Tolerances are **PROJECT ENGINEERING DEFAULTS, not clinical acceptance
  criteria.** They answer "did this retrain regress against what is already
  serving?" The values match the tolerances the gate's original unit tests were
  written against, per "prefer an existing intended threshold".
- `gate_settings()` falls back to `DEFAULT_MAX_AUPRC_DROP` / `DEFAULT_MAX_UTILITY_DROP`
  when the section is absent, so the gate can never silently vanish.
- **Empty champion metrics pass** (bootstrap). The first `team_v1` model has
  nothing to regress against; the bootstrap `v1` model has no `metrics.json`.
  This is recorded in the log as `compared_against_champion_metrics: false`.
- An empty *candidate* metric set **fails**.

> A clinically meaningful acceptance bar cannot be set until a frozen, versioned
> hold-out cohort exists — see §16.

---

## 14. Promotion behaviour

```
train → evaluate → register_candidate → decide → PASS? ─ yes → promote_candidate
                         (always)                       └ no  → keep champion
```

| Property | Behaviour |
|---|---|
| Registration | **Always** happens, under `artifacts/models/model_<run timestamp>/`, after validating all 9 `REQUIRED_ARTIFACTS`. Atomic (`copytree` to `.tmp`, then `replace`). |
| Promotion | Only when the gate passes. Atomic pointer swap (temp file + `os.replace`). |
| Rejected challenger | **Kept on disk** with its artifacts and `metrics.json`. Never deleted. |
| Decision logging | Appended to `logs/retraining_history.jsonl` with `status`, `gate_passed`, `gate_reasons`, `champion_before`, `current_model_after`, `compared_against_champion_metrics`. |
| Testability | The decision lives in `src/pipelines/registry/promotion.py`, not in the DAG, so it is tested without Airflow. |

A rejected challenger can be promoted manually later with the rollback tool,
since it is already registered.

---

## 15. Rollback procedure

`src/pipelines/registry/model_registry.py::rollback_model`, with a CLI at
`scripts/rollback_model.py`.

```bash
python -m scripts.rollback_model --list
python -m scripts.rollback_model --to model_20260930_020000
```

Guarantees:

- Only an **already registered** version can be activated; an unknown version
  raises `FileNotFoundError` listing what is available.
- All 9 `REQUIRED_ARTIFACTS` are validated **before** the pointer moves.
- `threshold`, `pipeline` and `dataset_version` are read from the target model's
  own `threshold.json` / `metadata.json`, so the manifest always matches the
  model it points at.
- The pointer swap is atomic.
- **Nothing is deleted.** The model being rolled away from stays registered and
  can be re-activated.
- `previous_version → new_version` is appended to `logs/retraining_history.jsonl`
  with `action: "rollback"`.
- Rolling back to the already-active version is allowed and reports
  `changed: false`.

---

## 16. Known limitations intentionally deferred

Deliberately **not** addressed in Phase 0.

| # | Limitation | Why deferred |
|---|---|---|
| 1 | **Non-reproducible test split.** `secrets.randbelow(2**32)` per run; each model version is evaluated on a different test set. | Fixing it properly means introducing a frozen, versioned hold-out cohort — a data-management change, not a code change. **This is the top blocker for making the performance gate clinically meaningful**, because a 0.005 AUPRC tolerance is far tighter than split-to-split variance. |
| 2 | **Risk scores are uncalibrated** yet displayed as percentages. `positive_weight = 40` in a custom objective guarantees miscalibration. | Explicitly out of Phase 0 scope. Needs a calibration layer plus a clinical-communication decision. |
| 3 | **Concurrent uploads collide.** `_tmp_upload{suffix}` / `_tmp_watchlist_{idx}{suffix}` are fixed names in the process CWD, not per-session. Two simultaneous Streamlit users can overwrite each other's uploads. | Phase 0 forbids rewriting the Streamlit app. **This is a patient-safety defect and should be fixed early in Phase 1** (`tempfile.NamedTemporaryFile`). |
| 4 | **Missingness masks cover 1 of 40 columns** (`EtCO2` only); the vendored baseline masked all 40. | Explicitly deferred ("full missingness-mask redesign"). |
| 5 | **Rolling variance, not standard deviation.** | Explicitly deferred. |
| 6 | **Log-column selection bleeds across CV folds** — fold 0's choice is frozen for later folds. | Low severity: only a binary per-column transform decision leaks; all fitted statistics are still per-fold. Behaviour preserved deliberately. |
| 7 | **`data/quarantine/` is never written to.** `require_quality` raises; nothing moves the bad batch. | Belongs with the Spark ETL rewrite. |
| 8 | **`classify_source` is a stub** returning `"all"`, so per-hospital evaluation is impossible and `scopes` has only `"Full"`. | Needs a data decision about Set A/B cohorts. |
| 9 | **Two config keys are descriptive only** — `freeze_log_columns_after_bootstrap` and `remaining_missing_policy`. Now commented as such in `configs/retraining.yaml`; the behaviour they name is hard-coded. | Wiring them changes behaviour; out of Phase 0 scope. |
| 10 | **`tie_break_metric` is effectively dead.** Selection uses `max` on the tuple `(mean_auprc, mean_utility)`, so utility only breaks an exact float tie in AUPRC, which essentially never occurs. | Behavioural change; deferred. |
| 11 | **No prediction-log rotation or retention**, and `patient_id` is stored unhashed. | Security/ops, deferred. |
| 12 | **No drift detection.** The monitoring page shows alert volume, not statistical drift. | Explicitly deferred. |
| 13 | **`lightgbm` is declared but unused** by `src/` and `app/` (notebook only). | Dependency cleanup, not correctness. |
| 14 | **`SepsydPipeline` is O(T²)** in stay length. | It is the reproducibility anchor; deliberately left alone. |

---

## 17. Reproducing a full baseline run

**Phase 0 did not execute a full-corpus training run, and no full-corpus metrics
are claimed anywhere in this document.**

### What was executed

An end-to-end smoke test over the 3 committed sample patients (126 rows):

```
RAW (3 patients, 126 rows) → canonicalize → GroupKFold CV → train
  → evaluate → register → performance gate → promote → team_v1 inference
```

It completed successfully: 415 features, `pipeline = team_v1`, 54 hours scored,
`ICULOS` preserved exactly, and the real `artifacts/current_model.json` was
**not** modified (the smoke test used a temporary registry).

> **These samples contain zero positive labels** (verified: `SepsisLabel` sums to
> 0 across all 3 patients). The run therefore yielded `AUROC = nan` and
> `AUPRC = 0.0`. **This proves the plumbing, not the model.** No performance
> conclusion can be drawn from it.

### What is required for a real baseline run

1. **The full PhysioNet/CinC 2019 corpus** — 40,336 `.psv` files.
   - `https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/`
   - `https://physionet.org/files/challenge-2019/1.0.0/training/training_setB/`
   - Or the Kaggle mirror via `scripts/download_kaggle_data.ps1`.
2. Place the corpus in `data/raw/` (flat or `training_setA/` + `training_setB/`;
   both are discovered by `rglob`). Place the retraining batch in
   `data/incoming/`.
3. `pip install -r requirements.txt` — **including `apache-airflow==3.2.2`**,
   which is absent from the current development environment and is why 3 tests
   skip.
4. Set `PYTHONPATH` to the project root and start Airflow; trigger the
   `sepsis_retraining` DAG.
5. Expected memory: the full pipeline materialises the dataset in RAM at several
   points, with an estimated **6–7 GB peak per CV fold**, repeated across 19 fold
   preparations (3 candidates × 3 search folds + 10 finalization folds). This is
   an estimate; it has **not** been measured.

### Not yet captured — required before Phase 1 completes

No timing or memory benchmark exists. There is currently **no baseline number
against which any Spark speedup could be claimed.** Capturing wall-clock and peak
RSS for silver → gold → `prepare_fold` → train at 1 k / 10 k / 40 k patients
remains outstanding.

---

## 18. Phase 0 change inventory

| Area | Files |
|---|---|
| Key contract & alignment | `src/pipelines/processing/feature_builder.py`, `src/pipelines/processing/model_matrix.py` (new) |
| Call sites routed through the shared builder | `training/ml_adapter.py`, `training/trainer.py`, `training/evaluator.py`, `training/cv_search.py`, `inference/pipelines/team_v1.py` |
| Training/serving decoupling | `src/shared/math.py` (new), `training/objectives.py` (re-export) |
| Promotion & rollback | `registry/model_registry.py`, `registry/promotion.py` (new), `validation/performance_gate.py`, `dags/sepsis_retraining_dag.py`, `scripts/rollback_model.py` (new) |
| Configuration | `configs/retraining.yaml`, `requirements.txt` |
| UI / duplicate-logic drift | `app/streamlit_app.py`, `app/pages/1_predict.py`, `src/narrative/context.py` |
| Tests | 5 new files, 3 updated, 1 fixture added |
| Docs | this file, `docs/BIGDATA_MIGRATION_CONTRACT.md`, `app/sample_data/README.md` |

See [`BIGDATA_MIGRATION_CONTRACT.md`](BIGDATA_MIGRATION_CONTRACT.md) for the
invariants the PySpark implementation must preserve.
