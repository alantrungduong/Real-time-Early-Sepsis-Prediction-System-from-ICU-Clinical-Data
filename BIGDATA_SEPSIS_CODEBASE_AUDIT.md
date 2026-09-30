# Big Data Readiness Audit — Early Sepsis Prediction from ICU Clinical Data

**Audit type:** Read-only technical audit / knowledge transfer
**Audited commit:** `d55a6102c2c75c744203f54c1c0e6c241451b041` (branch `main`, working tree clean)
**Audit date:** 2026-09-30
**Scope:** Entire repository. No source file was modified.

---

## How to read this report

Every claim below is tagged with its evidence class:

| Tag | Meaning |
|---|---|
| **[VERIFIED]** | Read directly in source, or executed against the repo during this audit |
| **[INFERRED]** | Logically derived from verified source, but not executed end-to-end |
| **[UNVERIFIED]** | Claimed by documentation only; could not be confirmed from code or data present |

Implementation status uses four levels, as requested:

| Level | Meaning |
|---|---|
| **IMPLEMENTED** | Working code exists and is wired into a runnable path |
| **PARTIAL** | Code exists but is incomplete, unwired, or never exercised |
| **DOCUMENTED ONLY** | Described in README/docs, no corresponding code |
| **NOT PRESENT** | No trace in the repository |

> **Headline finding.** This repository is a competent single-machine ML/MLOps prototype. It contains **zero Big Data infrastructure** — no Spark, no Kafka, no HDFS, no streaming, no distributed anything. The only Big-Data-adjacent technologies present are **Apache Parquet** (via pandas/pyarrow) and **Apache Airflow 3** (orchestration only, no cluster deployment). The medallion Bronze/Silver/Gold layout that the README advertises is real, but it is a **local-filesystem directory convention driven entirely by pandas**, not a data lake.

---

## Table of contents

1. [Repository overview](#1-repository-overview)
2. [Current system architecture](#2-current-system-architecture)
3. [Data pipeline audit](#3-data-pipeline-audit)
4. [Data scale](#4-data-scale)
5. [Machine learning pipeline](#5-machine-learning-pipeline)
6. [Sepsis prediction semantics](#6-sepsis-prediction-semantics)
7. [Model registry / MLOps](#7-model-registry--mlops)
8. [UI / application](#8-ui--application)
9. [Logging / monitoring / security](#9-logging--monitoring--security)
10. [Big Data readiness audit](#10-big-data-readiness-audit)
11. [Pandas → PySpark migration analysis](#11-pandas--pyspark-migration-analysis)
12. [Batch vs streaming analysis](#12-batch-vs-streaming-analysis)
13. [Reusability assessment](#13-reusability-assessment)
14. [Technical debt / bugs / risks](#14-technical-debt--bugs--risks)
15. [Test coverage](#15-test-coverage)
16. [Final gap analysis](#16-final-gap-analysis)
17. [Recommended migration roadmap](#17-recommended-migration-roadmap)
18. [Executive summary](#18-executive-summary)

---

## 1. Repository overview

### 1.1 Purpose

An **early sepsis warning system** for ICU patients, built on the PhysioNet/Computing in Cardiology Challenge 2019 dataset. It does two distinct things:

1. **Reproduces a published baseline** — the Sepsyd team's CinC 2019 gradient-boosted-tree solution, vendored in `vendor/sepsyd_original/` and ported to a modern XGBoost JSON artifact.
2. **Wraps that problem in a production-style retraining + serving stack** — batch ingestion, a medallion data layout, an Airflow retraining DAG, a home-grown JSON model registry, and a Streamlit clinical UI.

### 1.2 Languages and stack

| Category | Detail | Evidence |
|---|---|---|
| Language | Python `>=3.10` | [pyproject.toml](pyproject.toml) |
| Core data | pandas, numpy `<3` | [requirements.txt](requirements.txt) |
| ML | xgboost `>=2.0,<4`, scikit-learn, lightgbm | [requirements.txt](requirements.txt) |
| Orchestration | apache-airflow `==3.2.2` (Airflow 3 TaskFlow SDK) | [dags/sepsis_retraining_dag.py:10](dags/sepsis_retraining_dag.py#L10) |
| Storage format | pyarrow `>=15.0` → Parquet | [src/pipelines/processing/silver_pipeline.py:89](src/pipelines/processing/silver_pipeline.py#L89) |
| UI | streamlit, altair | [app/streamlit_app.py](app/streamlit_app.py), [app/components/results_view.py:5](app/components/results_view.py#L5) |
| LLM narrative | `requests` → Gemini / Groq REST | [src/narrative/providers.py](src/narrative/providers.py) |
| Serialization | joblib (CV results only) | [dags/sepsis_retraining_dag.py:164-165](dags/sepsis_retraining_dag.py#L164-L165) |
| Testing | pytest `>=8,<10` | [pytest.ini](pytest.ini) |

> **[VERIFIED] `altair` is imported by [app/components/results_view.py:5](app/components/results_view.py#L5) and [app/pages/3_model_monitoring.py:6](app/pages/3_model_monitoring.py#L6) but is *not* declared in [requirements.txt](requirements.txt).** It currently resolves only as a transitive dependency of Streamlit.

### 1.3 Entry points

| Entry point | Command | File |
|---|---|---|
| Streamlit app | `streamlit run app/streamlit_app.py` | [app/streamlit_app.py](app/streamlit_app.py) |
| Offline CLI | `python -m src.inference.cli --input <file.psv>` | [src/inference/cli.py](src/inference/cli.py) |
| Airflow DAG | DAG id `sepsis_retraining` | [dags/sepsis_retraining_dag.py:232](dags/sepsis_retraining_dag.py#L232) |
| Artifact bootstrap | `python scripts/bootstrap_artifacts.py` | [scripts/bootstrap_artifacts.py](scripts/bootstrap_artifacts.py) |
| Tests | `pytest tests/ -v` | [tests/](tests/) |

### 1.4 Directory tree (important paths only)

```text
Early-Sepsis-Prediction-from-ICU-Clinical-Data/
├── app/                                  # Streamlit UI (presentation layer only)
│   ├── streamlit_app.py                  # entry point, sidebar model status, st.navigation
│   ├── pages/
│   │   ├── 1_predict.py                  # single-patient upload → predict → review
│   │   ├── 2_unit_watchlist.py           # multi-patient ranked worklist
│   │   └── 3_model_monitoring.py         # reads prediction JSONL logs
│   ├── components/                       # upload, validation, results, narrative, bundle
│   └── sample_data/*.psv                 # 3 demo patients
├── artifacts/                            # MODEL REGISTRY ROOT (filesystem)
│   ├── current_model.json                # the "active model" pointer  ← serving reads this
│   ├── models/v1/                        # bootstrap Sepsyd model (model/preprocessor/feature_config)
│   └── runs/                             # per-DAG-run working dirs (gitignored)
├── configs/
│   ├── data_schema.json                  # canonical column list, aliases, patient id regex
│   └── retraining.yaml                   # THE pipeline config (paths, CV, model, threshold)
├── dags/sepsis_retraining_dag.py         # Airflow 3 DAG, 10 linear tasks
├── data/                                 # medallion layout — LOCAL FILESYSTEM, all gitignored
│   ├── raw/                              # bootstrap .psv corpus (EDA + first gold build)
│   ├── incoming/                         # new retraining batches land here
│   ├── bronze/<batch_id>/                # verbatim copy / safe unzip
│   ├── silver/<batch_id>/patients.parquet
│   ├── gold/<dataset_version>/features.parquet + patient_manifest.parquet
│   ├── quarantine/                       # EMPTY — no code writes here
│   └── registry/                         # batch_*.json + dataset_v*.json
├── docs/
│   ├── DATASET_OVERVIEW.md               # PhysioNet 2019 data dictionary (VI)
│   ├── REPORT.md                         # prior self-assessment (VI) — partly stale
│   └── PRODUCTION_STRUCTURE_PROPOSAL.md  # proposed refactor (VI)
├── logs/
│   ├── predictions/*.jsonl               # per-day inference log
│   └── retraining_history.jsonl          # per-DAG-run log
├── notebooks/
│   ├── eda_v2_pipeline_aligned.ipynb     # current EDA
│   ├── reproduction/                     # Sepsyd baseline reproduction + original paper
│   └── archive/                          # historical: model-comparison, XAI/SHAP, EDA v1
├── scripts/                              # bootstrap, legacy pickle→JSON conversion, kaggle dl
├── src/
│   ├── shared/                           # paths.py, schema.py  (cross-cutting constants)
│   ├── pipelines/                        # TRAINING SIDE
│   │   ├── config.py                     # yaml/json config loading, path resolution
│   │   ├── ingestion/                    # batch_detector.py, bronze_pipeline.py
│   │   ├── processing/                   # cleaning, feature_engineering, feature_builder,
│   │   │                                 #   preprocessor, silver_pipeline, gold_pipeline
│   │   ├── training/                     # cv_search, trainer, evaluator, utility,
│   │   │                                 #   objectives, ml_adapter
│   │   ├── validation/                   # quality_gate.py (wired), performance_gate.py (NOT wired)
│   │   ├── registry/                     # model_registry.py, dataset_registry.py
│   │   └── observability/                # retraining_logger.py
│   ├── inference/                        # SERVING SIDE
│   │   ├── loader.py                     # manifest → ModelArtifact, mtime cache
│   │   ├── predictor.py                  # PIPELINE_REGISTRY dispatch
│   │   ├── pipelines/{sepsyd,team_v1}.py # two parallel inference implementations
│   │   ├── validator.py, io.py, logger.py, monitoring.py, escalation.py, cli.py
│   └── narrative/                        # LLM explanation layer (Gemini/Groq + template)
├── tests/                                # 11 test files + conftest + 1 fixture patient
└── vendor/sepsyd_original/               # UNMODIFIED CinC 2019 submission (incl. its Dockerfile)
```

### 1.5 Responsibility of each major directory

| Directory | Responsibility |
|---|---|
| `app/` | Streamlit presentation only. Holds no ML logic; delegates to `src/inference/`. |
| `src/shared/` | Constants shared by training and serving: filesystem paths (env-overridable) and the PhysioNet column schema. |
| `src/pipelines/` | The **training/batch** side. Ingestion → medallion processing → CV/training → validation gates → registry. |
| `src/inference/` | The **serving** side. Loads the active artifact, validates uploads, dispatches to a pipeline, logs predictions. |
| `src/narrative/` | Optional LLM layer that turns a prediction table into prose. Never blocks prediction (template fallback). |
| `dags/` | The single Airflow DAG that chains `src/pipelines/` into a monthly retraining run. |
| `configs/` | Externalised configuration. `retraining.yaml` is the single source of truth for the batch pipeline. |
| `artifacts/` | The model registry itself — a directory tree plus a JSON pointer file. |
| `data/` | The medallion data lake — plain local directories. Everything except 3 sample files is gitignored. |
| `vendor/` | Pristine third-party baseline, kept as the conversion source. Not imported by `src/`. |
| `notebooks/` | Exploration and baseline reproduction. **Not** imported by any production code path. |
| `scripts/` | One-off operational utilities. |

### 1.6 Docker / containers

**[VERIFIED] There is no Docker configuration for this project.** The only `Dockerfile` in the repo is [vendor/sepsyd_original/Dockerfile](vendor/sepsyd_original/Dockerfile) — `FROM python:3.7.3-stretch`, part of the original 2019 challenge submission, used only as the isolated environment for the legacy pickle conversion described in [scripts/convert_legacy_sepsyd_model.sh](scripts/convert_legacy_sepsyd_model.sh).

There is **no** `docker-compose.yml`, no `Makefile`, no `.github/` CI workflow.

---

## 2. Current system architecture

### 2.1 Reconstructed flow

The system has **two loops that share exactly one file**: `artifacts/current_model.json`.

```
╔═══════════════════════ OFFLINE / BATCH LOOP (Airflow, monthly) ═══════════════════════╗
║                                                                                       ║
║   data/incoming/*.psv|.zip|.csv                                                       ║
║          │  detect_batch()          batch_detector.py — sha256 over all files         ║
║          │                           dedupe vs data/registry/batch_*.json             ║
║          ▼                                                                            ║
║   data/bronze/<batch_id>/           create_bronze() — copy2 / safe unzip (zip-slip     ║
║          │                           guarded). No parsing, no schema.                 ║
║          ▼                                                                            ║
║   data/silver/<batch_id>/           build_silver() — pandas read_csv per file,        ║
║     patients.parquet                 alias rename, patient_id from filename,          ║
║          │                           monotonic-ICULOS + duplicate checks,             ║
║          │                           physiological outlier → NaN, concat, sort,       ║
║          │                           to_parquet                                       ║
║          ▼                                                                            ║
║   quality gate                      validate_silver() + require_quality()             ║
║          │                           required cols, label domain, dup (pid,ICULOS),   ║
║          │                           monotonicity, missingness warnings               ║
║          ▼                                                                            ║
║   data/gold/<dataset_version>/      build_gold() — read parent gold parquet,          ║
║     features.parquet                 drop overlapping patients, concat new batch,     ║
║     patient_manifest.parquet         sort, rewrite WHOLE cumulative dataset           ║
║          │                           + register_dataset() (sha256 of manifest)        ║
║          ▼                                                                            ║
║   cross_validate                    random 80/20 patient split (NEW SEED EVERY RUN)   ║
║          │                           run_training_workflow():                          ║
║          │                             3 candidates × GroupKFold(3) search            ║
║          │                             → best by (AUPRC, utility)                     ║
║          │                             → GroupKFold(10) finalization                  ║
║          │                             → threshold sweep on OOF by utility            ║
║          ▼                                                                            ║
║   train                             train_final_model() on FULL train split           ║
║          │                           refit preprocessor (frozen log cols),            ║
║          │                           add_lookback → 415 features,                     ║
║          │                           xgb.train with weighted-logloss objective        ║
║          │                           writes 8 artifacts + metadata.json               ║
║          ▼                                                                            ║
║   evaluate                          evaluate_model() on held-out test split           ║
║          │                           → metrics.json                                   ║
║          ▼                                                                            ║
║   register_and_promote              register_model() (atomic copytree + rename)       ║
║          │                           promote_model() (atomic os.replace of pointer)   ║
║          │                           ⚠ NO PERFORMANCE COMPARISON — always promotes    ║
║          ▼                                                                            ║
║   artifacts/current_model.json  ◄───────────── THE ONLY HANDOFF POINT                 ║
╚═══════════════════════════════════════│═══════════════════════════════════════════════╝
                                        │  (mtime-cached read)
╔═══════════════════════════════════════▼═══════ ONLINE / REQUEST LOOP ═════════════════╗
║                                                                                       ║
║   User uploads .psv/.csv  ──▶  app/components/upload.py  ──▶  read_patient_file()     ║
║                                        │                                              ║
║                                        ▼                                              ║
║                                validate_patient_df()  (schema, ICULOS monotonic/uniq) ║
║                                        │                                              ║
║                                        ▼                                              ║
║                                run_prediction()  ──▶  ModelLoader.get_artifact()      ║
║                                        │                                              ║
║                                        ▼                                              ║
║                          PIPELINE_REGISTRY[artifact.pipeline]                         ║
║                             ├── "sepsyd"  → SepsydPipeline   (O(T²) incremental)      ║
║                             └── "team_v1" → TeamV1Pipeline   (vectorised, one pass)   ║
║                                        │                                              ║
║                                        ▼                                              ║
║                    DataFrame[ICULOS, risk_score, prediction] + patient_id + version   ║
║                                        │                                              ║
║                    ┌───────────────────┼───────────────────┐                          ║
║                    ▼                   ▼                   ▼                          ║
║          log_prediction()      results_view.py      narrative/ (Gemini→Groq→template) ║
║          logs/predictions/     Altair chart,        LLM prose summary                 ║
║          <date>.jsonl          escalation tier,                                       ║
║                    │            Hour-1 bundle                                         ║
║                    ▼                                                                  ║
║          3_model_monitoring.py  (daily volume, per-version elevated rate)             ║
╚═══════════════════════════════════════════════════════════════════════════════════════╝
```

### 2.2 Direct answers

| Question | Answer | Evidence |
|---|---|---|
| **How does data enter?** | Two disjoint ways. **Batch:** files dropped into `data/incoming/` are picked up by the DAG. **Interactive:** a user uploads one file (or many, on the watchlist page) through Streamlit. There is no API, no socket, no queue. | [batch_detector.py:41](src/pipelines/ingestion/batch_detector.py#L41), [app/components/upload.py:21](app/components/upload.py#L21) |
| **How is data stored?** | Local filesystem. Bronze = verbatim files; Silver + Gold = **Parquet** written by `pandas.DataFrame.to_parquet` (pyarrow). Metadata = JSON sidecars. | [silver_pipeline.py:89](src/pipelines/processing/silver_pipeline.py#L89), [gold_pipeline.py:39](src/pipelines/processing/gold_pipeline.py#L39) |
| **How does preprocessing work?** | Two stages. **Batch-level** (silver): alias rename + physiological range clipping to NaN. **Fold-level** (training/inference): `fit_preprocessor` / `transform_patients` — grouped forward-fill, age/gender median fallback, signed-log on skewed columns, z-score standardisation. | [preprocessor.py:84-137](src/pipelines/processing/preprocessor.py#L84-L137) |
| **How does feature engineering work?** | `add_all_feature_engineering` composes 6 helpers over 5 vitals, producing **43 engineered columns**; `add_lookback` then stacks 5 hours → **415 model features**. All grouped by `patient_id`. | [feature_engineering.py:291](src/pipelines/processing/feature_engineering.py#L291), verified by execution |
| **How does training work?** | XGBoost `Booster` via `xgb.train` with a **custom weighted-logloss objective** (`positive_weight=40`). Hyperparameters chosen by 3-candidate grid over GroupKFold(3), finalised with GroupKFold(10). | [cv_search.py](src/pipelines/training/cv_search.py), [trainer.py](src/pipelines/training/trainer.py) |
| **How does evaluation work?** | `evaluate_model` loads the candidate's own artifacts, transforms the held-out **test** split, and writes `metrics.json` (AUROC, AUPRC, Accuracy, F1, Precision, Sensitivity, Specificity, FPR, Utility, confusion matrix). | [evaluator.py:44-74](src/pipelines/training/evaluator.py#L44-L74) |
| **How does inference work?** | `run_prediction` validates, loads the artifact, dispatches on `artifact.pipeline`. Returns a per-ICU-hour DataFrame. | [predictor.py:22-52](src/inference/predictor.py#L22-L52) |
| **How are artifacts stored?** | `artifacts/models/<version>/` with 9 required files; XGBoost model as **portable JSON** (`booster.save_model`), preprocessor as JSON (dataclass `asdict`). | [model_registry.py:13-23](src/pipelines/registry/model_registry.py#L13-L23) |
| **How are versions handled?** | Directory-per-version + a single atomically-replaced pointer `artifacts/current_model.json`. Version id = `model_<run timestamp>`. | [model_registry.py:57-83](src/pipelines/registry/model_registry.py#L57-L83) |
| **How are logs stored?** | Two JSONL files. Predictions → `logs/predictions/<YYYY-MM-DD>.jsonl`. Retraining runs → `logs/retraining_history.jsonl`. | [logger.py](src/inference/logger.py), [retraining_logger.py](src/pipelines/observability/retraining_logger.py) |
| **How does the UI reach the model?** | **In-process Python import.** No HTTP, no RPC. Streamlit imports `src.inference.*` directly. | [app/pages/1_predict.py:16-18](app/pages/1_predict.py#L16-L18) |
| **Does retraining exist?** | Yes — IMPLEMENTED as an Airflow DAG. | [dags/sepsis_retraining_dag.py](dags/sepsis_retraining_dag.py) |
| **Is it automated?** | Yes, on a schedule; but it is **new-data-gated** — no batch in `data/incoming/` ⇒ `AirflowSkipException`. | [dag:79-83](dags/sepsis_retraining_dag.py#L79-L83) |
| **Is there scheduling?** | Yes: cron `0 2 1 * *` (02:00 on the 1st of each month), `max_active_runs=1`, `catchup=False`, 1 retry. | [configs/retraining.yaml:2](configs/retraining.yaml#L2) |
| **Are there APIs/services?** | **No.** [VERIFIED] No FastAPI/Flask/uvicorn/route handlers anywhere in the repo. | grep over all `*.py` |

### 2.3 A structural observation

**[VERIFIED] The model the repo actually serves is not the model the pipeline produces.**

[artifacts/current_model.json](artifacts/current_model.json) declares `"pipeline": "sepsyd"`, `"model_version": "v1"` — the **vendored 2019 baseline**, converted to JSON by `scripts/bootstrap_artifacts.py`. The entire Airflow DAG produces `team_v1` models. `artifacts/models/v1/` contains only 3 files (`model.json`, `preprocessor.json`, `feature_config.json`) — it is missing the 6 other files in `REQUIRED_ARTIFACTS`, which confirms **the DAG has never successfully promoted a model in this repository**. The `team_v1` path is exercised only by unit tests with synthetic models.

---

## 3. Data pipeline audit

### 3.1 Raw data

| Property | Value | Evidence |
|---|---|---|
| Format | `.psv` (pipe-delimited), one file per patient; `.csv` and `.zip` also accepted on ingest | [io.py:18-27](src/inference/io.py#L18-L27), [batch_detector.py:10](src/pipelines/ingestion/batch_detector.py#L10) |
| Source | PhysioNet/CinC Challenge 2019, DOI `10.13026/v64v-d857`; repackaged on Kaggle as `nguyenhoangthaotrinh/sepsyd-data` | [docs/DATASET_OVERVIEW.md](docs/DATASET_OVERVIEW.md) |
| Schema | 41 columns = 8 vitals + 26 labs + 6 demographics + `SepsisLabel` | [configs/data_schema.json](configs/data_schema.json), [src/shared/schema.py](src/shared/schema.py) |
| Patient identifier | **Not a column.** Derived from the filename stem (`p000001.psv` → `p000001`), validated against regex `^p[0-9]{6}$` | [silver_pipeline.py:26](src/pipelines/processing/silver_pipeline.py#L26), [data_schema.json](configs/data_schema.json) |
| Time representation | `ICULOS` — integer hours since ICU admission. **No wall-clock timestamp exists anywhere in the data.** | [DATASET_OVERVIEW.md](docs/DATASET_OVERVIEW.md), verified in sample `.psv` |
| Verified sample dims | `p000001.psv` 54×41, `p000003.psv` 48×41, `p100001.psv` 24×41 | executed during audit |

> **[VERIFIED] The absence of a wall-clock timestamp is the single most important constraint for a streaming migration.** `ICULOS` is a *logical* hour counter, not event time. Spark Structured Streaming's watermarking, windowing, and late-data handling are all built on event time. Any Kafka/streaming design must **synthesise an ingestion timestamp** and treat `ICULOS` as a sequence number.

### 3.2 Preprocessing

| Operation | Implemented? | File / function | Input → Output |
|---|---|---|---|
| Outlier handling | **IMPLEMENTED** | [cleaning.py:22](src/pipelines/processing/cleaning.py#L22) `filter_absolute_outliers` | DataFrame → DataFrame; values outside `PHYSIOLOGICAL_RANGES` (Temp 20–50, O2Sat 21–100, HR 0–300) set to `NaN` |
| Forward fill | **IMPLEMENTED** | [cleaning.py:116](src/pipelines/processing/cleaning.py#L116) `forward_fill_impute` | Per-patient `.ffill()`, grouped by `patient_col` |
| Default / normal values | **IMPLEMENTED** | [cleaning.py:89](src/pipelines/processing/cleaning.py#L89) `age_gender_normal_values` | Leading NaNs filled from fitted age+gender medians; falls back to clinical defaults (HR 75, Temp 37, O2Sat 98) |
| Fitted fallback table | **IMPLEMENTED** | [cleaning.py:52](src/pipelines/processing/cleaning.py#L52) `fit_age_gender_normal_values` | Fitted on **training patients only**, persisted in `preprocessor.json` |
| Log transformation | **IMPLEMENTED** | [preprocessor.py:66](src/pipelines/processing/preprocessor.py#L66) `_signed_log` | `sign(x)·log1p(|x|)` on columns whose \|skew\| > 1.0 |
| Skew-based column selection | **IMPLEMENTED** | [preprocessor.py:75](src/pipelines/processing/preprocessor.py#L75) `_select_log_columns` | Selected on fold-0 train, then **frozen** for all later folds |
| Normalization | **IMPLEMENTED** | [preprocessor.py:132-136](src/pipelines/processing/preprocessor.py#L132-L136) | z-score using train-fold means/stds; std==0 or non-finite → 1.0 |
| Remaining-NaN policy | **IMPLEMENTED** | [preprocessor.py:135](src/pipelines/processing/preprocessor.py#L135) | filled with the fitted train-fold **mean** |
| Masking features | **PARTIAL** | [feature_engineering.py:278](src/pipelines/processing/feature_engineering.py#L278) `add_etco2_mask` | Only **one** mask column (`EtCO2_mask`). The vendored Sepsyd baseline masks **all 40** variables ([vendor/.../get_sepsis_score.py:29-31](vendor/sepsyd_original/get_sepsis_score.py#L29-L31)). |

> **[VERIFIED] Config drift:** `configs/retraining.yaml` declares `remaining_missing_policy: "fold_train_mean_then_zero"` and `freeze_log_columns_after_bootstrap: true`. **Neither key is read by any code.** Only `skew_threshold` and `impute_columns` are consumed ([preprocessor.py:90,102](src/pipelines/processing/preprocessor.py#L90)). The behaviours they describe happen to be implemented, but they are hard-coded, not configuration-driven.

> **[VERIFIED] Imputation is far narrower than it appears.** `configs/retraining.yaml` sets `impute_columns: ["HR", "O2Sat", "Temp"]`. Only those **3 of 40** clinical columns get forward-fill + normal-value imputation. The other 37 (including all 26 labs) keep their NaNs until the blanket `fillna(fitted.fill_values[column])` at [preprocessor.py:135](src/pipelines/processing/preprocessor.py#L135), i.e. mean imputation with **no missingness indicator**. Given PhysioNet lab columns are >90% missing, this discards a strong signal that the original Sepsyd baseline explicitly preserved via masks.

### 3.3 Feature engineering

All implemented in [src/pipelines/processing/feature_engineering.py](src/pipelines/processing/feature_engineering.py), driven by `configs/retraining.yaml → features`. Applied to 5 vitals: `HR, O2Sat, Temp, SBP, Resp`.

| Requested feature | Status | Function | Output columns |
|---|---|---|---|
| Rolling mean | **IMPLEMENTED** | `add_moving_features` (line 36) | `{col}_moving_mean_w6` ×5 |
| Rolling std | **PARTIAL — variance, not std** | `add_moving_features` | `{col}_moving_var_w6` ×5 (`.rolling().var()`) |
| Rolling slope | **IMPLEMENTED (bonus)** | `_rolling_slope` (line 26) | `{col}_moving_slope_w6` ×5 — `np.polyfit` degree 1 per window |
| Delta / diff | **IMPLEMENTED** | `add_delta_features` (line 84) | `{col}_delta_lag1h` ×5, NaN→0 |
| Expanding statistics | **IMPLEMENTED** | `add_expanding_features` (line 110) | `{col}_expanding_{mean,min,max}` ×15 |
| Lag features | **IMPLEMENTED** | `add_lookback` ([feature_builder.py:34](src/pipelines/processing/feature_builder.py#L34)) | `{col}__t-{0..4}` — 83 cols × 5 hours = 415 |
| Missing masks | **PARTIAL** | `add_etco2_mask` (line 278) | `EtCO2_mask` ×1 only |
| Patient-level grouping | **IMPLEMENTED** | every helper accepts `patient_col`; `engineer_patient_features` always passes `"patient_id"` | — |
| Clinical scores (bonus) | **IMPLEMENTED** | `add_partial_qsofa` (155), `add_news` (188) | `partial_qSOFA`, `NEWS` + 5 `NEWS_*` components |

**[VERIFIED by execution]** on `data/raw/training_setA/p000001.psv`:

```
raw psv                    : 54 rows × 41 cols
+ patient_id, source       : 54 × 43
after feature engineering  : 54 × 86      (43 engineered columns added)
model feature columns      : 83           (excludes patient_id, source, SepsisLabel)
after add_lookback(hours=5): 54 × 415     ← final model input width
```

The 43 engineered columns are exactly: 15 moving (mean/var/slope × 5), 5 delta, 1 `partial_qSOFA`, 6 NEWS (5 components + total), 15 expanding (mean/min/max × 5), 1 `EtCO2_mask`.

### 3.4 Data leakage analysis

This is the strongest part of the codebase. Each check below was traced to source.

| Leakage vector | Verdict | Evidence |
|---|---|---|
| **Train/test split by patient?** | ✅ **Correct.** The DAG builds a per-patient manifest and splits **patient ids**, stratified by whether the patient ever became septic. Row-level frames are then filtered by id set — no patient can straddle the split. | [dag:136-147](dags/sepsis_retraining_dag.py#L136-L147) |
| **GroupKFold or equivalent?** | ✅ **Correct.** `GroupKFold(n_splits=folds).split(frame, groups=patient_ids)` — patient-level grouping in both the 3-fold search and the 10-fold finalization. | [cv_search.py:27,40](src/pipelines/training/cv_search.py#L27) |
| **Preprocessing fitted on train only?** | ✅ **Correct.** `prepare_fold` calls `fit_preprocessor(train_patients, ...)` then applies `transform_patients` to train *and* valid with that single fitted object. Means, stds, fill values and age/gender medians all come from the training fold. | [ml_adapter.py:19-21](src/pipelines/training/ml_adapter.py#L19-L21) |
| **Gold layer stores leaked features?** | ✅ **Correct and deliberate.** `build_gold` writes only cleaned raw columns, and stamps `"prepared_features_are_fold_specific": true` into `feature_schema.json`. Engineering/standardisation is intentionally deferred to fold time. | [gold_pipeline.py:66-76](src/pipelines/processing/gold_pipeline.py#L66-L76) |
| **Do rolling features use future data?** | ✅ **No.** `.rolling(window=w)` and `.expanding()` in pandas are **trailing** by default (no `center=True` anywhere). `.diff(lag)` looks backward. | [feature_engineering.py:62,133,100](src/pipelines/processing/feature_engineering.py#L62) |
| **Do lag features use future data?** | ✅ **No.** `add_lookback` writes `matrix[lag:, start:start+n] = values[:-lag]` — row *t* receives row *t−lag*. Confirmed by [tests/test_feature_builder.py](tests/test_feature_builder.py). | [feature_builder.py:51](src/pipelines/processing/feature_builder.py#L51) |
| **Does forward-fill leak forward in time?** | ✅ **No.** `.ffill()` propagates past→future only. | [cleaning.py:161](src/pipelines/processing/cleaning.py#L161) |
| **Does normalization leak test statistics?** | ✅ **No at fold level.** ⚠️ **But see below.** | — |

#### Two residual leakage concerns

**⚠️ [VERIFIED] Concern 1 — log-column selection bleeds across folds.**

In [cv_search.py:39-48](src/pipelines/training/cv_search.py#L39-L48):

```python
frozen_log_columns: list[str] | None = None
for fold, (train_index, valid_index) in enumerate(splitter.split(...)):
    prepared = prepare_fold(..., frozen_log_columns=frozen_log_columns)
    frozen_log_columns = prepared["preprocessor"].log_columns   # ← set from fold 0
```

Fold 0 selects which columns get the signed-log transform (by skewness on *its* training data), and that choice is then **frozen for folds 1..n−1**. Since fold 0's training set contains patients that are in the *validation* sets of later folds, a small amount of information crosses the fold boundary.

*Severity:* **LOW**. What leaks is a binary per-column transform decision, not any fitted statistic — means/stds/fills are still refit per fold. The design intent (a stable feature schema across folds, so `add_lookback` produces identical column ordering) is legitimate. But it is a real, if minor, deviation from strict fold isolation, and it is undocumented in code.

**⚠️ [VERIFIED] Concern 2 — the threshold is selected on the full out-of-fold prediction vector.**

[cv_search.py:78-90](src/pipelines/training/cv_search.py#L78-L90) pools OOF probabilities across **all** folds and sweeps the decision threshold to maximise normalized utility over that pooled set. The chosen threshold is then shipped in `threshold.json` and used to compute test metrics in `evaluate_model`.

*Severity:* **LOW–MEDIUM**. This is standard and defensible practice (the threshold is tuned on out-of-fold predictions, never on the held-out test set). However, the threshold *is* tuned on the same data that produced the model selection, so reported utility on the CV set is optimistic. Test-set utility in `metrics.json` remains honest because the test split was never touched.

#### ⚠️ [VERIFIED] A latent, currently-dormant correctness bug in `add_lookback`

This is the most consequential finding for a Big Data migration, so it is documented precisely.

[add_lookback](src/pipelines/processing/feature_builder.py#L34) builds its output by iterating `feature_frame.groupby(patient_col, sort=False)` and `np.vstack`-ing the per-patient blocks. The returned matrix is therefore in **groupby order** (all of patient A's rows, then all of patient B's). But the labels are taken separately, in **original frame row order**:

```python
# ml_adapter.py:25,32
x_train, lookback_columns = add_lookback(train, fitted.feature_columns, ...)
"y_train": train[label].to_numpy(dtype=np.float32),
```

These two orderings coincide **only if each patient's rows are contiguous in the frame**. Demonstrated during this audit:

```python
f = pd.DataFrame({'patient_id': ['p1','p2','p1','p2'],
                  'HR':         [10., 20., 11., 21.],
                  'y':          [0,   1,   0,   1  ]})
m, names = add_lookback(f, ['HR'], hours=2, padding=-1.0)
# m[:,0] == [10, 11, 20, 21]   (groupby order)
# f['HR'] == [10, 20, 11, 21]  (frame order)
# ALIGNED? False
```

Features and labels silently misalign — no exception, no warning, just a scrambled training set.

**Is it currently triggered? No.** The invariant holds today because [gold_pipeline.py:35](src/pipelines/processing/gold_pipeline.py#L35) sorts by `["patient_id", "ICULOS"]`, `GroupKFold` returns ascending indices, and `.iloc[]` preserves order. At inference, `TeamV1Pipeline` handles exactly one patient.

**Why it matters enormously for this project's stated direction:** the invariant is **undocumented and unasserted**, and it is precisely the invariant that distributed engines break. A Spark `groupBy`, `repartition`, `join`, or any non-deterministic shuffle destroys row order by design. Porting this function to PySpark without an explicit ordering key and an alignment assertion would silently corrupt every training run — producing a model that trains, evaluates, and promotes without error while learning from shuffled labels.

*Severity:* **HIGH** (latent now; **CRITICAL** the moment distributed processing is introduced).

---

## 4. Data scale

### 4.1 Known figures

| Quantity | Value | Status |
|---|---|---|
| Patients (full corpus) | **40,336** (Set A 20,336 + Set B 20,000) | [VERIFIED] documented in [docs/DATASET_OVERVIEW.md:139](docs/DATASET_OVERVIEW.md) |
| Patients in repo | **3** sample `.psv` files | [VERIFIED] the rest is gitignored |
| Raw columns | **41** (40 clinical + `SepsisLabel`) | [VERIFIED] by reading sample files |
| Engineered columns added | **43** | [VERIFIED] by execution |
| Model feature columns (pre-lookback) | **83** | [VERIFIED] by execution |
| Final model input width | **415** (83 × 5 lookback hours) | [VERIFIED] by execution |
| Rows per patient (sampled) | 54, 48, 24 | [VERIFIED] |
| **Total rows (full corpus)** | **≈ 1.5–1.6 M** | **[INFERRED]** — 40,336 patients × ~40 h. **Not stated anywhere in the repo**; do not quote as fact without measuring. |

### 4.2 Does the implementation load everything into RAM?

**[VERIFIED] Yes — repeatedly, and at several points it holds more than one full copy.**

| Location | What it loads |
|---|---|
| [silver_pipeline.py:43-44](src/pipelines/processing/silver_pipeline.py#L43-L44) `load_raw_patients` | `pd.concat` of **every** `.psv` under `data/raw/` in one frame |
| [silver_pipeline.py:84](src/pipelines/processing/silver_pipeline.py#L84) `build_silver` | list of per-file frames, then one `pd.concat` |
| [gold_pipeline.py:22-34](src/pipelines/processing/gold_pipeline.py#L22-L34) `build_gold` | reads the **entire previous gold dataset**, concatenates the new batch, and **rewrites the whole cumulative dataset** each run |
| [dag:134](dags/sepsis_retraining_dag.py#L134) `cross_validate` | `pd.read_parquet` of the full gold features |
| [ml_adapter.py:25-26](src/pipelines/training/ml_adapter.py#L25-L26) `prepare_fold` | builds `X_train` **and** `X_valid` dense float32 matrices simultaneously |

**[INFERRED] Memory estimate at full scale** (1.6 M rows):

| Object | Size |
|---|---|
| Gold feature frame (83 cols, float64) | ≈ 1.06 GB |
| `X_train` dense float32, 415 cols, 90% of rows | ≈ 2.4 GB |
| `X_valid` dense float32, 415 cols, 10% | ≈ 0.27 GB |
| `xgb.DMatrix` copies of both | ≈ 2.7 GB additional |
| **Peak per fold** | **≈ 6–7 GB** |

And `run_training_workflow` performs this **19 times sequentially** (3 candidates × 3 search folds + 10 finalization folds), each rebuilding the preprocessor and both matrices from scratch.

### 4.3 Bottlenecks ranked by expected severity at scale

| Rank | Operation | File / line | Why it hurts |
|---|---|---|---|
| 1 | **`_rolling_slope` via `.rolling().apply(raw=False)`** | [feature_engineering.py:69,79](src/pipelines/processing/feature_engineering.py#L69) | Calls `np.polyfit` **once per row per column** through a Python callback with `raw=False` (constructs a `pd.Series` each call). 5 columns × 1.6 M rows = **8 M Python-level `polyfit` calls**. This is almost certainly the single slowest operation in the codebase. |
| 2 | **`build_gold` full-dataset rewrite** | [gold_pipeline.py:34,39](src/pipelines/processing/gold_pipeline.py#L34) | Every retrain reads + concatenates + rewrites the entire history. Cost grows linearly with total accumulated data, regardless of batch size. Classic write-amplification. |
| 3 | **19× repeated `prepare_fold`** | [cv_search.py:112-132](src/pipelines/training/cv_search.py#L112-L132) | Full preprocessing + feature engineering + lookback recomputed for every candidate and every fold. No caching. |
| 4 | **`add_lookback` densification** | [feature_builder.py:41-55](src/pipelines/processing/feature_builder.py#L41-L55) | Materialises a 5× wider dense matrix, per-patient, then `np.vstack`. Peak = 2 copies. |
| 5 | **`groupby.transform(lambda …)`** | [feature_engineering.py:64-70,130-141](src/pipelines/processing/feature_engineering.py#L64-L70) | Python-lambda transforms over ~40 k groups; no vectorised fast path. |
| 6 | **`SepsydPipeline.predict_patient` — O(T²)** | [sepsyd.py:77-84](src/inference/pipelines/sepsyd.py#L77-L84) | Re-runs `compute_sepsis_score` over `data[:t+1]` for every `t`, with a nested Python loop inside. A 336-hour stay ⇒ ~56 k row-iterations, each with a 39-wide inner loop. |
| 7 | **`pd.concat` in silver** | [silver_pipeline.py:84](src/pipelines/processing/silver_pipeline.py#L84) | Holds a list of ~40 k small frames before concatenating. |
| 8 | **`_files_for_batch` + checksum** | [batch_detector.py:13-28](src/pipelines/ingestion/batch_detector.py#L13-L28) | Single-threaded SHA-256 over every byte of every file in the batch. |
| 9 | **Per-patient `.groupby` validation loop** | [silver_pipeline.py:73-77](src/pipelines/processing/silver_pipeline.py#L73-L77) | Python loop over every patient, twice (silver + quality gate). |
| 10 | **SHAP** | `notebooks/archive/reproduce-xai.ipynb` only | Not in any production path. Not a runtime concern today. |

---

## 5. Machine learning pipeline

### 5.1 Models actually implemented

| Model | Where | In production path? |
|---|---|---|
| **XGBoost `Booster`** (custom objective) | [trainer.py:43](src/pipelines/training/trainer.py#L43), [cv_search.py:52](src/pipelines/training/cv_search.py#L52) | ✅ **Yes** — the only trained model in `src/` |
| **XGBoost `Booster`** (vendored, pre-trained) | [sepsyd.py](src/inference/pipelines/sepsyd.py) + `artifacts/models/v1/model.json` | ✅ **Yes** — currently the *served* model |
| Decision Tree | `notebooks/archive/model-comparison.ipynb` | ❌ Notebook only |
| Random Forest | `notebooks/archive/model-comparison.ipynb` | ❌ Notebook only |
| LightGBM | `notebooks/archive/model-comparison.ipynb` | ❌ Notebook only |
| Logistic Regression / CatBoost | — | **NOT PRESENT** [VERIFIED by grep] |

> `lightgbm` is declared in `requirements.txt` but is **not imported by any file under `src/` or `app/`** — it exists solely for the archived comparison notebook.

### 5.2 Training configuration (the production model)

| Aspect | Implementation | Evidence |
|---|---|---|
| Library | `xgboost.train` returning a `Booster` (not the sklearn wrapper) | [trainer.py:43](src/pipelines/training/trainer.py#L43) |
| Entry point | `train_final_model(frame, config, schema, cv_result, output_dir, dataset_version)` | [trainer.py:17](src/pipelines/training/trainer.py#L17) |
| Hyperparameter search | **Manual 3-candidate grid**, not a search library. `[{depth 4, eta .1}, {depth 3, eta .1}, {depth 4, eta .05}]` | [configs/retraining.yaml:38-41](configs/retraining.yaml#L38-L41) |
| Class imbalance | **Custom weighted log-loss objective**, `positive_weight = 40.0`. Gradient `w·(p−y)`, Hessian `w·p·(1−p)`. Not `scale_pos_weight`. | [objectives.py:11-20](src/pipelines/training/objectives.py#L11-L20) |
| CV strategy | `GroupKFold` on `patient_id`: **3 folds** for search, **10 folds** for finalization | [cv_search.py:27](src/pipelines/training/cv_search.py#L27), [retraining.yaml:29-30](configs/retraining.yaml#L29-L30) |
| Early stopping | ✅ `early_stopping_rounds=20` on a validation `DMatrix`, `custom_metric=auprc_metric`, `maximize=True` | [cv_search.py:57-61](src/pipelines/training/cv_search.py#L57-L61) |
| Final round count | `mean(best_iteration across folds) + 1` — **no early stopping in the final fit** (no validation set exists) | [cv_search.py:98](src/pipelines/training/cv_search.py#L98), [trainer.py:46](src/pipelines/training/trainer.py#L46) |
| Threshold selection | Sweep 0.05→0.95 step 0.05, maximise **normalized utility** on pooled OOF predictions | [utility.py:71-83](src/pipelines/training/utility.py#L71-L83) |
| Probability calibration | **NOT PRESENT** — raw `sigmoid(margin)`; no Platt/isotonic | [VERIFIED by grep] |

> **Note on the custom objective:** because `obj=` is supplied, XGBoost outputs **raw margins**, not probabilities. Every consumer must apply `sigmoid` manually. All four call sites do so correctly ([cv_search.py:65](src/pipelines/training/cv_search.py#L65), [evaluator.py:69](src/pipelines/training/evaluator.py#L69), [team_v1.py:51](src/inference/pipelines/team_v1.py#L51)) — but note that `SepsydPipeline` does **not** ([sepsyd.py:65](src/inference/pipelines/sepsyd.py#L65)), correctly so, because the vendored model was trained with a standard objective and already emits probabilities. This asymmetry is undocumented and is an easy future footgun.

### 5.3 Metrics — which actually exist

All computed in `_metric_set` ([evaluator.py:26-41](src/pipelines/training/evaluator.py#L26-L41)) and written to `metrics.json`.

| Metric | Present? | Implementation |
|---|---|---|
| AUROC | ✅ | `roc_auc_score` |
| AUPRC | ✅ | `average_precision_score` (also used as the CV early-stopping metric) |
| Precision | ✅ | `precision_score(zero_division=0)` |
| Recall / Sensitivity | ✅ | key `"Sensitivity"` = `tp/(tp+fn)`, computed from the confusion matrix |
| F1 | ✅ | `f1_score(zero_division=0)` |
| Specificity | ✅ | `tn/(tn+fp)` |
| **Clinical / Normalized Utility** | ✅ | [utility.py:49](src/pipelines/training/utility.py#L49) `normalized_utility` — faithful implementation of the official Challenge score |
| Accuracy | ✅ (bonus) | `accuracy_score` |
| False Positive Rate | ✅ (bonus) | `fp/(fp+tn)` |
| Confusion matrix | ✅ (bonus) | raw `tn/fp/fn/tp` |

**[VERIFIED] The utility implementation is faithful.** `UTILITY_PARAMS` = `dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1.0, min_u_fn=-2.0, u_fp=-0.05, u_tn=0.0` — matching the published Challenge 2019 scoring. `normalized_utility` correctly computes `(observed − inaction) / (best − inaction)` with per-patient `best` and `inaction` baselines.

> **Scope limitation:** `evaluate_model` computes metrics for a single scope, `"Full"` ([evaluator.py:72](src/pipelines/training/evaluator.py#L72)), and `evaluate_performance_gate` iterates `for scope in ("Full",)` — a one-element tuple. The plumbing for per-hospital-system (Set A vs Set B) breakdown exists (`valid_sources` is computed in [ml_adapter.py:36](src/pipelines/training/ml_adapter.py#L36)) but is **never used**; `classify_source` returns the constant `"all"` for every patient ([silver_pipeline.py:13-15](src/pipelines/processing/silver_pipeline.py#L13-L15)).

### 5.4 How the final model is selected — exact sequence

```
run_training_workflow(train_frame, config, schema)          # cv_search.py:105
  │
  ├─ for each of 3 candidates:
  │     run_group_cv(..., n_splits=3)
  │       → mean_auprc, mean_utility, best_threshold, mean_best_iteration
  │
  ├─ best_search = max(results, key=lambda r: (r["mean_auprc"], r["mean_utility"]))
  │       ▲ Python tuple comparison: AUPRC first, utility ONLY as tie-break
  │         (exact float equality on AUPRC — a tie is practically impossible,
  │          so `tie_break_metric: "utility"` in the config is effectively dead)
  │
  ├─ final_result = run_group_cv(..., params=best_search["params"], n_splits=10)
  │       → re-derives best_threshold and mean_best_iteration on 10 folds
  │
  └─ train_final_model(train_frame, ..., cv_result=final_result)
        → refits preprocessor on the FULL train split (log columns frozen from CV)
        → xgb.train for exactly mean_best_iteration rounds, no early stopping
        → writes model.json + 7 sidecars + metadata.json(status="candidate")

evaluate_model(candidate_dir, test_frame, ...)              # held-out test split
  → metrics.json

register_and_promote(...)                                    # dag:197
  → register_model()  : validates 9 REQUIRED_ARTIFACTS, atomic copytree + replace
  → promote_model()   : atomic os.replace of artifacts/current_model.json
  ⚠ NO GATE. The candidate is ALWAYS promoted.
```

---

## 6. Sepsis prediction semantics

This section matters most clinically, so each answer is traced to code.

| Question | Answer | Evidence |
|---|---|---|
| **What does one prediction represent?** | The modelled probability that `SepsisLabel == 1` **at that specific ICU hour**, for that patient, given only data up to and including that hour. | [team_v1.py:52-57](src/inference/pipelines/team_v1.py#L52-L57) |
| **Is prediction per patient-hour?** | ✅ **Yes.** Output is one row per input row: `DataFrame[ICULOS, risk_score, prediction]`, asserted by [test_prediction.py:42](tests/test_prediction.py#L42) (`len(results) == len(sample_patient_df)`). | — |
| **Is the target ~6 h before onset?** | ✅ **Yes — inherited from the dataset, not constructed here.** In PhysioNet 2019, `SepsisLabel` is already shifted so that it turns 1 **six hours before** `t_sepsis`. | [docs/DATASET_OVERVIEW.md](docs/DATASET_OVERVIEW.md) |
| **How is `SepsisLabel` constructed/used?** | It is **consumed verbatim** — never derived, never shifted. [VERIFIED] there is **no `.shift()` call anywhere in the repository.** It is used as the training target ([trainer.py:41](src/pipelines/training/trainer.py#L41)), validated to be binary ([quality_gate.py:22-24](src/pipelines/validation/quality_gate.py#L22-L24)), aggregated with `max` for stratification ([gold_pipeline.py:43](src/pipelines/processing/gold_pipeline.py#L43)), and **dropped on the inference path** ([io.py:47-49](src/inference/io.py#L47-L49)). | — |
| **Where is the 6 h offset re-derived?** | Only inside the utility scorer: `t_sepsis = argmax(labels) − dt_optimal` = `argmax(labels) + 6`. This correctly inverts the dataset's built-in shift. | [utility.py:24](src/pipelines/training/utility.py#L24) |
| **Does inference use only data ≤ t?** | ✅ **Yes, for both pipelines.** `SepsydPipeline` is explicitly incremental (`data[: t + 1]`). `TeamV1Pipeline` computes the whole stay in one vectorised pass, but **every operation it uses is causal** (trailing `rolling`, `expanding`, backward `diff`, `ffill`, backward `add_lookback`), and normalisation constants come from the frozen `preprocessor.json`. The batch computation is therefore mathematically equivalent to incremental scoring. | [sepsyd.py:78-80](src/inference/pipelines/sepsyd.py#L78-L80), [team_v1.py:34-41](src/inference/pipelines/team_v1.py#L34-L41) |
| **Probability or class?** | **Both.** `risk_score` ∈ [0,1] and `prediction` ∈ {0,1}. | [team_v1.py:52-57](src/inference/pipelines/team_v1.py#L52-L57) |
| **How is the threshold applied?** | `prediction = (probabilities >= artifact.threshold)`. The threshold travels **in the manifest**, so serving and training stay consistent without a code change. | [team_v1.py:56](src/inference/pipelines/team_v1.py#L56), [loader.py:115](src/inference/loader.py#L115) |
| **Low / Watch / Elevated implemented?** | ✅ **Yes**, as *ratio-to-threshold* bands: `ratio = score / threshold`; Low `<0.6`, Watch `≥0.6`, Elevated `≥1.0`. Each tier carries an action, responsible role, and target response time. | [escalation.py:24-62](src/inference/escalation.py#L24-L62) |
| **Is patient history required?** | ✅ **Yes, and this is a hard architectural constraint.** Scoring hour *t* needs a 6-hour rolling window, the full expanding history since admission, a 1-hour delta, and 5 hours of lagged features — i.e. the whole stay from admission to *t*. | [retraining.yaml:20-25](configs/retraining.yaml#L20-L25) |

### 6.1 Discrepancies between clinical intent and code

| # | Discrepancy | Severity |
|---|---|---|
| 1 | **Two different escalation implementations.** [escalation.py:55](src/inference/escalation.py#L55) (`get_escalation_tier`, ratio-based, used by the UI) and [context.py:10-15](src/narrative/context.py#L10-L15) (`_risk_status`, used by the LLM narrative) both compute Low/Watch/Elevated **independently**. They currently agree numerically (both use 0.6·threshold and 1.0·threshold), but they are duplicate logic with no shared constant — a change to one will silently desynchronise the UI badge from the narrative text. | MEDIUM |
| 2 | **`Low` tier semantics for `threshold == 0`.** `get_escalation_tier` guards division by zero with `ratio = inf`, correctly escalating. `_risk_status` has no such guard but compares directly, so it is safe. Asymmetric defensive coding. | LOW |
| 3 | **UI copy is hard-coded to the wrong pipeline.** [app/pages/1_predict.py:92](app/pages/1_predict.py#L92) states *"Scores each ICU hour using the Sepsyd pipeline"* and [app/streamlit_app.py:76](app/streamlit_app.py#L76) says *"scored with the Sepsyd gradient-boosted model"* — regardless of whether the active manifest is `sepsyd` or `team_v1`. After a successful DAG promotion the UI would misreport which model produced the score. | MEDIUM |
| 4 | **Default threshold fallback of 0.5 in the UI.** `threshold = float(manifest.get("threshold", 0.5))` ([1_predict.py:28](app/pages/1_predict.py#L28), [2_unit_watchlist.py:31](app/pages/2_unit_watchlist.py#L31)). If the manifest fails to load, the UI silently renders bands and a threshold line at 0.5 while no prediction can actually run. Cosmetic, but a misleading default in a clinical display. | LOW |
| 5 | **The model is not calibrated**, yet `risk_score` is displayed to clinicians as a percentage (`f"{latest_score:.1%}"`) and charted on a 0–100 % axis. With `positive_weight=40` in a custom objective, the output sigmoid is **badly miscalibrated by construction** — a displayed "34 %" does not mean a 34 % chance of sepsis. | **HIGH** (clinical communication risk) |

---

## 7. Model registry / MLOps

### 7.1 Capability matrix

| Capability | Status | Evidence |
|---|---|---|
| Model versioning | **IMPLEMENTED** | `artifacts/models/model_<run_ts>/`; collision refused via `FileExistsError` ([model_registry.py:49-50](src/pipelines/registry/model_registry.py#L49-L50)) |
| Model metadata | **IMPLEMENTED** | `metadata.json` — dataset_version, feature_schema_version, n_features, trained_at, status, pipeline, model_format ([trainer.py:76-85](src/pipelines/training/trainer.py#L76-L85)) |
| Preprocessing version | **PARTIAL** | The fitted preprocessor is fully serialised (`preprocessor.json`), but carries **no version string**. Versioning is implicit in the model directory. |
| Feature schema version | **IMPLEMENTED** | `feature_schema_version` = `features.feature_set` (`"cleaning_all_features_h5_v1"`), plus an explicit ordered `feature_schema.json` **enforced at evaluation time** ([evaluator.py:65-67](src/pipelines/training/evaluator.py#L65-L67)) |
| Threshold version | **IMPLEMENTED** | `threshold.json` per model + duplicated into the manifest |
| Dataset version | **IMPLEMENTED** | `dataset_v<N>` monotonic counter + `sha256` of the patient manifest ([dataset_registry.py:43](src/pipelines/registry/dataset_registry.py#L43)) |
| Active-model pointer | **IMPLEMENTED** | `artifacts/current_model.json`, written atomically via temp-file + `os.replace` ([model_registry.py:80-82](src/pipelines/registry/model_registry.py#L80-L82)) |
| Model promotion | **PARTIAL — unconditional** | `promote_model` works and is atomic, but **no gate guards it** |
| **Rollback** | **NOT PRESENT** | No code reverts the pointer. Manual JSON editing is the only recourse. Old versions *are* retained on disk, so rollback is possible but entirely manual. |
| Retraining | **IMPLEMENTED** | The Airflow DAG |
| Scheduled retraining | **IMPLEMENTED** | cron `0 2 1 * *` |
| Retraining triggered by new data | **IMPLEMENTED** | Skips unless a new, non-duplicate batch exists in `data/incoming/` |
| **Drift detection** | **NOT PRESENT** | `3_model_monitoring.py` shows *alert volume* per day/version — an operational proxy, not statistical drift. No PSI, KS, KL, or population-stability computation anywhere. |
| **Experiment tracking** | **NOT PRESENT** | No MLflow/W&B. `cv_results.json` + `logs/retraining_history.jsonl` are the only record. [VERIFIED] the single "mlflow" string in the repo is a sentence in `docs/REPORT.md` explaining that MLflow is *not* used. |

### 7.2 ⚠️ CRITICAL — the performance gate is dead code, and would crash if naively wired

[VERIFIED] Three independent facts:

1. **[src/pipelines/validation/performance_gate.py](src/pipelines/validation/performance_gate.py) exists** and implements a sensible champion-vs-challenger comparison.
2. **Nothing imports it** except its own unit test. `dags/sepsis_retraining_dag.py` imports `quality_gate` but **not** `performance_gate`. `register_and_promote` ([dag:197-218](dags/sepsis_retraining_dag.py#L197-L218)) calls `register_model` then `promote_model` with no comparison.
3. **`configs/retraining.yaml` has no `performance_gate` key.** The function reads `config["performance_gate"]["max_auprc_drop"]` at [line 12](src/pipelines/validation/performance_gate.py#L12) — so calling it with the real project config raises `KeyError`. Its test passes only because [tests/test_performance_gate.py:6](tests/test_performance_gate.py#L6) defines a **local stub config**:
   ```python
   CONFIG = {"performance_gate": {"max_auprc_drop": 0.005, "max_utility_drop": 0.01}}
   ```

**Consequence:** every successful DAG run overwrites the production model pointer, no matter how much worse the new model is. A data-quality-passing but pathological batch (e.g. a cohort with almost no positives) would train a degenerate model and silently promote it to the clinical UI. There is no automated rollback.

This is a textbook example of the difference between *documented* control and *enforced* control: the file's existence, plus its green test, creates a false impression of protection.

### 7.3 ⚠️ HIGH — the test split is re-randomised on every run

[dag:137-143](dags/sepsis_retraining_dag.py#L137-L143):

```python
seed = secrets.randbelow(2**32)
train_ids, test_ids = train_test_split(..., random_state=seed, stratify=...)
```

A **cryptographically random, unrecorded-in-config seed** is drawn per run (it *is* saved into `split_metadata.json`, so a run is auditable after the fact, but not reproducible ahead of time).

Two consequences:

1. **Runs are not reproducible.** Re-running the DAG on identical data yields a different split, different model, different metrics.
2. **Cross-version metric comparison is invalid.** `metrics.json` for model N and model N+1 are computed on **different test sets**. So if the performance gate were wired up as written, it would compare AUPRC values that are not commensurable — and a 0.005 tolerance is far tighter than the split-to-split variance would be.

Fixing the gate therefore requires **first** establishing a frozen, versioned hold-out set. Note that [data/incoming/README.md](data/incoming/README.md) already says *"Không đặt fixed-test patients vào đây"* ("Do not put fixed-test patients here"), implying a frozen test set was intended — but no code creates or maintains one.

### 7.4 Serialization and loading

| Artifact | Written | Read |
|---|---|---|
| `model.json` | `booster.save_model()` — portable XGBoost JSON | `xgb.Booster().load_model()`, format-allowlisted to `{xgboost_json, xgboost_ubj}` ([loader.py:63](src/inference/loader.py#L63)) |
| `preprocessor.json` | `json.dumps(fitted.to_dict())`; `(age, gender)` tuple keys encoded as `"age|gender"` strings | `FittedPreprocessor.from_dict()` splits on `"|"` ([preprocessor.py:30-45](src/pipelines/processing/preprocessor.py#L30-L45)) |
| `cv_result.joblib` | `joblib.dump` — **the only pickle-based artifact** | `joblib.load` inside the DAG only; never loaded by serving |
| `current_model.json` | temp-file + `os.replace` (atomic) | `ModelLoader`, cached on manifest **mtime** ([loader.py:97-103](src/inference/loader.py#L97-L103)) |

**Good:** the model format is explicitly allowlisted, so an attacker who can write the manifest cannot force an arbitrary deserializer. The legacy pickle path is quarantined into a documented, Docker-isolated one-off conversion.

**Fragile:** the `"age|gender"` key encoding round-trips through `float(...)` — a `NaN` age or gender (entirely possible in ICU data) would serialize as `"nan|1.0"` and reload as `(nan, 1.0)`, which can never match a lookup because `nan != nan`. Such entries become permanently dead table rows. *Severity: LOW* (it degrades silently to clinical defaults).

---

## 8. UI / application

### 8.1 Pages

| Page | File | Purpose |
|---|---|---|
| Patient prediction (default) | [app/pages/1_predict.py](app/pages/1_predict.py) | 4-step workflow: load → validate → predict → review |
| Unit watchlist | [app/pages/2_unit_watchlist.py](app/pages/2_unit_watchlist.py) | Multi-patient upload, ranked by latest risk, escalation counts, per-patient raw data and bundle checklist |
| Model monitoring | [app/pages/3_model_monitoring.py](app/pages/3_model_monitoring.py) | Aggregates `logs/predictions/*.jsonl`: daily volume, per-version elevated rate, raw log |
| Shell / sidebar | [app/streamlit_app.py](app/streamlit_app.py) | `st.navigation`, model-status card (version, threshold, pipeline, updated_at), safety disclaimer |

### 8.2 Features present

- **File upload** — single (`1_predict`) and multiple (`2_unit_watchlist`), `.psv`/`.csv`, plus a sample-case selector.
- **Validation display** — errors, warnings, and a metadata JSON expander ([validation_panel.py](app/components/validation_panel.py)).
- **Risk visualisation** — Altair layered area + line + dashed threshold rule with label, 0–100 % y-axis ([results_view.py:14-45](app/components/results_view.py#L14-L45)).
- **Patient history** — the full hourly prediction table with a `ProgressColumn` risk bar and a disabled `CheckboxColumn` for the elevated flag.
- **Model information** — sidebar card + `model_version` column in the results table.
- **Escalation policy expander** — all three tiers with action, responsible role, and target minutes.
- **Hour-1 Sepsis Bundle checklist** — appears only at the `Elevated` tier; tracks per-item completion timestamps and elapsed-vs-60-min target in `st.session_state` ([bundle_checklist.py](app/components/bundle_checklist.py)).
- **LLM narrative** — auto-generated post-prediction, cached by `(patient_id, n_rows, latest_score)` ([narrative_panel.py](app/components/narrative_panel.py)).
- **Safety disclaimers** — present in the sidebar, results view, escalation panel, bundle checklist, and narrative caption. Consistently applied.

### 8.3 Features **absent**

| Expected | Status |
|---|---|
| **Retraining controls** | **NOT PRESENT.** No UI can trigger, monitor, or roll back a DAG run. The Airflow UI is the only control surface, and it is not integrated. |
| Rollback / model selection | **NOT PRESENT.** The UI can only display the active model. |
| Drift charts | **NOT PRESENT.** Monitoring shows alert volume only. |
| Authentication | **NOT PRESENT.** |

### 8.4 Trace of one prediction request

```
① USER            clicks "Run prediction"
                  app/pages/1_predict.py:97  st.button(...)
                       │
② UPLOAD          app/components/upload.py:16  render_upload_section()
                    ├─ st.file_uploader → bytes
                    ├─ writes Path(f"_tmp_upload{suffix}")   ⚠ FIXED NAME IN CWD
                    ├─ src/inference/io.py:30  read_patient_file(path)
                    │     → pd.read_csv(sep="|"), drop SepsisLabel, to_numeric coercion
                    │     → (df, patient_id from filename stem)
                    └─ stores df / patient_id in st.session_state
                       │
③ VALIDATE        src/inference/validator.py:27  validate_patient_df(df)
                    → 40 REQUIRED_COLUMNS present? ICULOS numeric, monotonic, unique?
                    → warn if any of HR/Temp/SBP/MAP/Resp/O2Sat >50% missing
                    → ValidationResult(is_valid, errors, warnings, metadata)
                       │
④ ORCHESTRATE     src/inference/predictor.py:22  run_prediction(df, patient_id, loader)
                    ├─ validate_patient_df  (again — second call, see §14)
                    ├─ src/inference/loader.py:91  ModelLoader.get_artifact()
                    │     → stat(manifest).st_mtime vs cache
                    │     → _parse_manifest() : 8 required fields
                    │     → xgb.Booster().load_model(artifacts/models/v1/model.json)
                    │     → json preprocessor + feature_config
                    │     → ModelArtifact(version, pipeline, threshold, model, ...)
                    └─ PIPELINE_REGISTRY[artifact.pipeline]
                       │
⑤ PREPROCESS +    ── if "team_v1" → src/inference/pipelines/team_v1.py:16
   FEATURES          ├─ frame["patient_id"] = "inference_patient"; frame["source"]="all"
                     ├─ FittedPreprocessor.from_dict(artifact.preprocessor)
                     ├─ src/pipelines/processing/preprocessor.py:120 transform_patients()
                     │     ├─ cleaning.forward_fill_impute (grouped ffill + age/gender fill)
                     │     ├─ feature_builder.engineer_patient_features()
                     │     │     └─ feature_engineering.add_all_feature_engineering()
                     │     │           moving(mean,var,slope) → delta → qSOFA → NEWS
                     │     │           → expanding(mean,min,max) → EtCO2 mask
                     │     ├─ _signed_log(fitted.log_columns)
                     │     └─ (x − fitted.means) / fitted.stds ; NaN → fitted.fill_values
                     ├─ feature_builder.add_lookback(..., hours=5)  → (T, 415)
                     └─ guard: artifact.model.num_features() == len(feature_names)
                    ── if "sepsyd"  → src/inference/pipelines/sepsyd.py:70
                         loop t = 0..T-1 : compute_sepsis_score(data[:t+1], ...)   [O(T²)]
                       │
⑥ MODEL           booster.predict(xgb.DMatrix(matrix), output_margin=True)
                  team_v1 → objectives.sigmoid(margins)       (custom objective ⇒ margins)
                  sepsyd  → model.predict(...) is already a probability
                       │
⑦ RESULT          DataFrame[patient_id, ICULOS, risk_score, prediction, model_version]
                  ├─ src/inference/logger.py:15  log_prediction()
                  │     → logs/predictions/<YYYY-MM-DD>.jsonl  (append, one JSON/line)
                  └─ st.session_state["last_results"] = results
                       │
⑧ VISUALIZE       app/components/results_view.py:48  render_results_view()
                    ├─ 4 KPI metrics (latest / peak / elevated hours / hours scored)
                    ├─ escalation.get_escalation_tier(latest_score, threshold) → badge
                    ├─ build_risk_chart() → Altair area+line+threshold rule
                    ├─ if Elevated → bundle_checklist.render_bundle_checklist()
                    ├─ st.dataframe(hourly predictions)
                    └─ narrative_panel.render_narrative_panel()
                          → src/narrative/service.py:15 generate_narrative()
                              build_prediction_summary() → resolve_provider()
                              Gemini → (on failure) Groq → (on failure) TemplateProvider
```

---

## 9. Logging / monitoring / security

### 9.1 What exists

| Capability | Status | Detail |
|---|---|---|
| Application logs | **NOT PRESENT** | No `logging` module configuration anywhere. Errors surface via `st.error` or stderr. |
| Prediction logs | **IMPLEMENTED** | `logs/predictions/<date>.jsonl` — timestamp, model_version, pipeline, input_file, patient_id, status, n_rows, n_positive, error ([logger.py:39-49](src/inference/logger.py#L39-L49)) |
| Training logs | **IMPLEMENTED** | `logs/retraining_history.jsonl` on both success and failure (via `on_failure_callback`) ([dag:39-50](dags/sepsis_retraining_dag.py#L39-L50)) |
| Audit logs | **PARTIAL** | The prediction log is an audit trail of *what was scored*, but records **no user identity** (none exists) and stores only aggregate counts, not the scores themselves — so a past prediction cannot be reconstructed. |
| Error handling | **PARTIAL** | Good in the inference layer: typed exceptions (`ModelLoadError`, `PredictionError`, `NarrativeError`), a template fallback for the LLM, `try/finally` on temp files. Weak elsewhere: `except Exception: pass` in [narrative/config.py:36-37](src/narrative/config.py#L36-L37) and a bare `except Exception` in [streamlit_app.py:53](app/streamlit_app.py#L53). |
| Schema validation | **IMPLEMENTED (twice)** | `validate_patient_df` at inference; `validate_silver` + `require_quality` in the batch pipeline. |
| Data-quality checks | **IMPLEMENTED** | Label domain, duplicate `(patient_id, ICULOS)`, ICULOS monotonicity, missingness warnings >95 %, patient-id regex, cross-file duplicate detection, physiological range clipping. |
| **Anonymization / pseudonymization** | **NOT PRESENT** | `patient_id` is taken verbatim from the uploaded filename and written to the prediction log. If a hospital uploads `MRN12345678.psv`, that identifier is persisted in plaintext JSONL. |
| **Authentication** | **NOT PRESENT** | |
| **Authorization** | **NOT PRESENT** | Any visitor sees every page, including all prediction history in `3_model_monitoring.py`. |
| Secrets handling | **PARTIAL — reasonable for a prototype** | Env vars first, then `st.secrets`; placeholder prefixes (`PASTE_`, `your-`, `YOUR_`) rejected; `.streamlit/secrets.toml` is gitignored; `.example` committed with no real key. ✅ **[VERIFIED] No secret is hard-coded anywhere.** |

### 9.2 Prototype vs production-ready

| Production-ready today | Prototype-only |
|---|---|
| Atomic artifact writes (temp + `os.replace`, `copytree`+`replace`) | Everything in `app/` — no auth, no session isolation |
| Zip-slip protection in bronze extraction ([bronze_pipeline.py:9-16](src/pipelines/ingestion/bronze_pipeline.py#L9-L16)), with a test | Prediction logging (no rotation, no retention, unbounded growth) |
| Model-format allowlisting in the loader | Monitoring (volume proxy, not drift) |
| Batch checksum deduplication | Error handling in the UI layer |
| Data-quality gate with fail-closed `require_quality` | `_tmp_upload*` temp-file handling |
| Schema enforcement at evaluation (`feature_names != expected` → raise) | No CI, no lint, no pre-commit |
| Feature-count guard at inference ([team_v1.py:42-46](src/inference/pipelines/team_v1.py#L42-L46)) | No rollback, no gate |

### 9.3 ⚠️ Specific security / robustness findings

1. **[HIGH] Fixed-name temp files in the working directory.** [upload.py:45-46](app/components/upload.py#L45-L46) writes `Path(f"_tmp_upload{suffix}")` and [2_unit_watchlist.py:47](app/pages/2_unit_watchlist.py#L47) writes `_tmp_watchlist_{idx}{suffix}` — **relative paths, in the process CWD, with names that do not vary by session**. Two concurrent Streamlit users (the normal deployment model) will overwrite each other's uploads, so **patient A can be scored against patient B's data**. In a clinical decision-support tool this is a patient-safety defect, not merely a concurrency bug. `tempfile.NamedTemporaryFile` would fix it.

2. **[MEDIUM] Patient identifiers persisted unhashed.** Filename → `patient_id` → prediction log. No pseudonymisation layer.

3. **[MEDIUM] Prediction log is world-readable through the UI.** `3_model_monitoring.py` renders the full raw log, including every `patient_id` and `input_file`, to any visitor.

4. **[LOW] PHI-adjacent data leaves the machine.** The narrative providers POST a `PredictionSummary` to Google/Groq. The summary contains `patient_id`, ICU hour counts, and risk scores — no vitals or labs, but the identifier does leave the perimeter. Not disclosed in the UI privacy copy.

5. **[LOW] `except Exception: pass`** around secret loading ([narrative/config.py:36](src/narrative/config.py#L36)) hides genuine misconfiguration as "no key configured".

---

## 10. Big Data readiness audit

**Method:** case-insensitive, binary-excluded grep over the entire working tree for each technology, then manual verification of every hit.

> **Note on false positives:** a naïve grep reports matches for `hdfs` (3), `hive` (16) and `dask` (1). **All are spurious** — `hive` is a substring of **arc*hive*** (`notebooks/archive/`, `zipfile` extraction code), and the `hdfs`/`dask` hits are inside **base64-encoded image blobs** in notebook cell outputs. Zero are real references.

| Technology | Status | Evidence |
|---|---|---|
| **Hadoop / HDFS** | **NOT PRESENT** | 0 genuine matches. All storage is `pathlib.Path` on a local filesystem. |
| **Apache Spark** | **NOT PRESENT** | 0 matches for `spark`, `SparkSession`, `SparkContext`. |
| **PySpark** | **NOT PRESENT** | 0 matches; absent from `requirements.txt`. |
| **Spark SQL** | **NOT PRESENT** | 0 matches. |
| **Spark ML / MLlib** | **NOT PRESENT** | 0 matches. |
| **Spark Structured Streaming** | **NOT PRESENT** | 0 matches. |
| **Apache Kafka** | **NOT PRESENT** | 0 matches for `kafka`, `KafkaProducer`, `confluent`, `bootstrap.servers`. |
| **Distributed computing** | **NOT PRESENT** | No Dask, Ray, Modin, multiprocessing, joblib `Parallel`, or `n_jobs`. Even XGBoost runs single-node (`tree_method: "hist"`, no `dask`/`distributed` param). |
| **Distributed storage** | **NOT PRESENT** | No S3/GCS/ABFS/MinIO client; no `s3://`-style URIs. All paths resolve under `PROJECT_ROOT`. |
| **Stream processing** | **NOT PRESENT** | No streaming framework. The only "hourly" semantics are rows in a static file. |
| **Data lake** | **PARTIAL** | The *layout* is a genuine medallion design and the *contracts* between layers are real. The *substrate* is a local directory tree driven by pandas. |
| **Bronze / Silver / Gold** | **IMPLEMENTED (single-node)** | `data/{bronze,silver,gold}/`, [bronze_pipeline.py](src/pipelines/ingestion/bronze_pipeline.py), [silver_pipeline.py](src/pipelines/processing/silver_pipeline.py), [gold_pipeline.py](src/pipelines/processing/gold_pipeline.py). Bronze = verbatim files; Silver/Gold = Parquet. Quarantine dir exists but **no code writes to it**. |
| **Parquet** | **IMPLEMENTED** | `pyarrow>=15.0`; `to_parquet`/`read_parquet` at 10 call sites. **The one genuinely Big-Data-compatible asset in the repo.** |
| **Delta Lake** | **NOT PRESENT** | 0 matches. No ACID layer, no time travel, no schema evolution — `build_gold` implements a hand-rolled overwrite-on-overlap merge instead. |
| **Airflow** | **IMPLEMENTED (code) / CONFIG ONLY (deployment)** | `apache-airflow==3.2.2` pinned; a complete, import-tested 10-task DAG. But **no `airflow.cfg`, no docker-compose, no executor configuration** — nothing defines *where* it runs. `tests/conftest.py` sets `AIRFLOW_HOME` only to make imports deterministic. |
| **MLflow** | **NOT PRESENT** | The single string match is prose in `docs/REPORT.md` stating MLflow is deliberately *not* used. |
| **Docker Compose cluster** | **NOT PRESENT** | No compose file. The only `Dockerfile` belongs to the vendored 2019 submission. |
| **Other Big Data infra** | **NOT PRESENT** | No Hive, Presto/Trino, Flink, Beam, Iceberg, Druid, Cassandra, Elasticsearch, Databricks. |

### 10.1 Summary

| Status | Technologies |
|---|---|
| **IMPLEMENTED** | Parquet; Bronze/Silver/Gold layout (single-node); Airflow DAG code |
| **PARTIAL** | Data lake (design yes, substrate no); Airflow (code yes, deployment no) |
| **CONFIG ONLY** | Airflow pin + schedule in `configs/retraining.yaml` with no runtime definition |
| **DOCUMENTED ONLY** | — (**notably, the repo does *not* over-claim**: neither README nor `docs/REPORT.md` asserts Spark/Kafka/HDFS) |
| **NOT PRESENT** | Spark (all components), Kafka, HDFS/Hadoop, Delta Lake, MLflow, streaming, distributed compute, distributed storage, Docker/compose |

**Assessment.** The repository is Big-Data-*shaped* but not Big-Data-*powered*. That is actually a favourable starting point: the **hard, domain-specific parts** (medallion contracts, patient-grouped CV, the official utility scorer, the artifact/registry protocol, the training↔serving contract test) are correct and reusable. What is missing is the **execution substrate** — and substrate is the most mechanical part of the migration.

---

## 11. Pandas → PySpark migration analysis

> Mapping only. No migration was implemented.

### 11.1 Operation-by-operation mapping

| # | Current operation | File / function | Current tech | Proposed Spark equivalent | Difficulty |
|---|---|---|---|---|---|
| 1 | Read many `.psv` files | [silver_pipeline.py:20](src/pipelines/processing/silver_pipeline.py#L20) `_read_patient` | `pd.read_csv(sep="|")` per file | `spark.read.option("sep","\|").option("header",True).schema(S).csv(path)` with `input_file_name()` to recover `patient_id` | **Low** |
| 2 | `patient_id` from filename | [silver_pipeline.py:26](src/pipelines/processing/silver_pipeline.py#L26) | `path.stem` | `F.regexp_extract(F.input_file_name(), r"(p\d{6})\.psv", 1)` | **Low** |
| 3 | Alias rename | [silver_pipeline.py:21](src/pipelines/processing/silver_pipeline.py#L21) | `df.rename(columns=…)` | `df.withColumnRenamed(...)` in a loop, or `select` with aliases | **Low** |
| 4 | Outlier → NaN | [cleaning.py:22](src/pipelines/processing/cleaning.py#L22) `filter_absolute_outliers` | boolean mask + `.loc` | `F.when(F.col(c).between(lo,hi), F.col(c)).otherwise(None)` | **Low** |
| 5 | `sort_values(["patient_id","ICULOS"])` | [silver_pipeline.py:44,85](src/pipelines/processing/silver_pipeline.py#L44), [gold_pipeline.py:35](src/pipelines/processing/gold_pipeline.py#L35) | pandas stable sort | **Do not global-sort.** Replace with an explicit `Window.partitionBy("patient_id").orderBy("ICULOS")` at each point of use. | **Medium** — this is a *semantic* change, not a translation; see §11.2 |
| 6 | `pd.concat` of per-file frames | [silver_pipeline.py:84](src/pipelines/processing/silver_pipeline.py#L84) | in-memory concat | Spark reads a whole directory natively — the concat **disappears** | **Low** (a deletion) |
| 7 | Per-patient forward fill | [cleaning.py:161](src/pipelines/processing/cleaning.py#L161) `.ffill()` | `groupby.ffill` | `F.last(col, ignorenulls=True).over(Window.partitionBy("patient_id").orderBy("ICULOS").rowsBetween(Window.unboundedPreceding, 0))` | **Medium** |
| 8 | Age/gender median fallback | [cleaning.py:52](src/pipelines/processing/cleaning.py#L52) `fit_age_gender_normal_values` | `groupby([age,gender]).median()` | `groupBy("Age","Gender").agg(F.percentile_approx(c, 0.5))`, then broadcast-join. **Note:** `percentile_approx` ≠ exact median — expect small numeric drift vs the pandas baseline. | **Medium** |
| 9 | Rolling mean (w=6) | [feature_engineering.py:64](src/pipelines/processing/feature_engineering.py#L64) | `groupby.rolling().mean()` | `F.avg(c).over(w.rowsBetween(-5, 0))` | **Low** |
| 10 | Rolling variance | [feature_engineering.py:66](src/pipelines/processing/feature_engineering.py#L66) | `.rolling().var()` | `F.var_samp(c).over(w.rowsBetween(-5,0))` — **verify ddof**: pandas `.var()` defaults to ddof=1 = `var_samp` ✔ | **Low** |
| 11 | **Rolling slope (`np.polyfit`)** | [feature_engineering.py:26,69](src/pipelines/processing/feature_engineering.py#L26) | `.rolling().apply(raw=False)` | **Rewrite in closed form.** For a fixed window with x = 0..n−1, the OLS slope is `(n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²)` — expressible entirely with `F.sum` window functions, **no UDF**. This is also the single biggest performance win available. | **High** (algorithmic rewrite, but high value) |
| 12 | Delta / diff | [feature_engineering.py:100](src/pipelines/processing/feature_engineering.py#L100) | `groupby.diff(1)` | `F.col(c) - F.lag(c, 1).over(w)`, then `F.coalesce(..., F.lit(0.0))` | **Low** |
| 13 | Expanding mean/min/max | [feature_engineering.py:130-141](src/pipelines/processing/feature_engineering.py#L130-L141) | `groupby.expanding()` | `F.avg/min/max(c).over(w.rowsBetween(Window.unboundedPreceding, 0))` | **Low** |
| 14 | qSOFA / NEWS scoring | [feature_engineering.py:155,188](src/pipelines/processing/feature_engineering.py#L155) | `np.select` over boolean Series | Chained `F.when(...).otherwise(...)` — pure row-wise, trivially parallel | **Low** |
| 15 | EtCO2 mask | [feature_engineering.py:278](src/pipelines/processing/feature_engineering.py#L278) | `.notna().astype(int)` | `F.col("EtCO2").isNotNull().cast("int")` | **Low** |
| 16 | Skew computation | [preprocessor.py:78](src/pipelines/processing/preprocessor.py#L78) | `Series.skew()` | `F.skewness(c)` — **verify bias correction**: pandas uses the *unbiased* (Fisher-Pearson adjusted) estimator, Spark's `skewness` is the *biased* one. Values differ; the `>1.0` threshold could flip a column. | **Medium** |
| 17 | Mean / std fitting | [preprocessor.py:108-116](src/pipelines/processing/preprocessor.py#L108-L116) | `.mean()`, `.std(ddof=0)` | `df.agg(F.mean(c), F.stddev_pop(c))` — note the code uses **ddof=0**, so `stddev_pop`, *not* `stddev` | **Low** (but easy to get wrong) |
| 18 | Standardisation + fillna | [preprocessor.py:135-136](src/pipelines/processing/preprocessor.py#L135-L136) | vectorised arithmetic | `(F.coalesce(c, F.lit(fill)) - mean) / std`, constants broadcast | **Low** |
| 19 | Signed log | [preprocessor.py:66](src/pipelines/processing/preprocessor.py#L66) | `np.sign·np.log1p·np.abs` | `F.signum(c) * F.log1p(F.abs(c))` | **Low** |
| 20 | **`add_lookback`** | [feature_builder.py:34](src/pipelines/processing/feature_builder.py#L34) | per-group numpy matrix fill | `F.lag(c, k).over(w)` for k = 1..4, `F.coalesce(..., lit(padding))`. **Must** carry `patient_id` + `ICULOS` + label through as columns and assemble with `VectorAssembler` — never rely on row order. See §3.4. | **High** (correctness-critical) |
| 21 | Gold merge (replace-on-overlap) | [gold_pipeline.py:29-34](src/pipelines/processing/gold_pipeline.py#L29-L34) | set difference + `pd.concat` | `previous.join(incoming.select("patient_id").distinct(), "patient_id", "left_anti").unionByName(incoming)` — or adopt **Delta Lake `MERGE INTO`**, which is what this hand-rolled logic is emulating | **Medium** |
| 22 | Patient manifest | [gold_pipeline.py:42-45](src/pipelines/processing/gold_pipeline.py#L42-L45) | `groupby.agg(first/max/size)` | `groupBy("patient_id").agg(F.first("source"), F.max("SepsisLabel"), F.count("*"))` | **Low** |
| 23 | Quality: duplicate `(pid, ICULOS)` | [quality_gate.py:25](src/pipelines/validation/quality_gate.py#L25) | `df.duplicated([...]).any()` | `df.groupBy("patient_id","ICULOS").count().filter("count > 1").limit(1).count() > 0` | **Low** |
| 24 | Quality: ICULOS monotonicity | [quality_gate.py:27-31](src/pipelines/validation/quality_gate.py#L27-L31) | Python loop over groups | `F.col("ICULOS") < F.lag("ICULOS").over(w)` → filter → count. **Removes a per-patient Python loop entirely.** | **Low** (high value) |
| 25 | Quality: missing rates | [quality_gate.py:34](src/pipelines/validation/quality_gate.py#L34) | `.isna().mean()` | single `df.agg(*[F.mean(F.col(c).isNull().cast("double")) for c in cols])` | **Low** |
| 26 | **`GroupKFold` by patient** | [cv_search.py:27](src/pipelines/training/cv_search.py#L27) | sklearn | No Spark equivalent. Assign `fold = abs(hash(patient_id)) % k` as a **column**, then filter — deterministic and distributable. | **Medium** |
| 27 | Stratified patient split | [dag:136-143](dags/sepsis_retraining_dag.py#L136-L143) | `sklearn.train_test_split` | `df.select("patient_id", label).distinct().sampleBy(label, fractions)` | **Medium** |
| 28 | **Model training** | [trainer.py:43](src/pipelines/training/trainer.py#L43) | `xgb.train`, single node | Three options — see §11.3 | **High** |
| 29 | **Utility score** | [utility.py:19](src/pipelines/training/utility.py#L19) `prediction_utility` | per-patient Python loop | `applyInPandas` (grouped map) over `patient_id` — keeps the *exact* verified implementation while distributing it | **Low–Medium** |
| 30 | Threshold sweep | [utility.py:71](src/pipelines/training/utility.py#L71) | Python loop × 19 thresholds | Cross-join predictions with a 19-row threshold frame, then a single grouped aggregation | **Medium** |
| 31 | Schema validation | [configs/data_schema.json](configs/data_schema.json) + ad-hoc checks | JSON + pandas checks | An explicit `StructType`, enforced at read (`.schema(S)`, `mode="FAILFAST"`) — **stronger** than today | **Low** (high value) |
| 32 | Batch checksum | [batch_detector.py:21](src/pipelines/ingestion/batch_detector.py#L21) | single-threaded SHA-256 | Keep on the driver; or replace with Delta/Iceberg transaction ids | **Low** |

### 11.2 The three things that will actually hurt

**① Row order is not a Spark concept.** Nine current operations depend on the frame being sorted `(patient_id, ICULOS)` with each patient contiguous. Spark DataFrames are **unordered multisets**; `sort()` followed by any shuffle loses the ordering. Every ordering dependency must become an explicit `Window.partitionBy("patient_id").orderBy("ICULOS")`. **The `add_lookback` alignment bug documented in §3.4 becomes an active data-corruption bug the moment this code meets a shuffle.** Mitigation: never pass bare matrices; keep `patient_id`, `ICULOS`, and the label as columns on the same row, and assemble features with `VectorAssembler`.

**② Numerical parity is not free.** `percentile_approx` ≠ exact median (#8); `F.skewness` is biased where pandas is unbiased (#16); `stddev` vs `stddev_pop` (#17); `var_samp` vs `var_pop` (#10). Each can silently shift which columns get log-transformed and what the standardisation constants are — changing the model without any error. **A parity harness comparing pandas and Spark feature frames row-for-row on a fixed patient sample is a prerequisite, not a nicety.**

**③ The 415-feature dense matrix.** Spark ML expects a single `Vector` column. `add_lookback`'s numpy output has to become `VectorAssembler` over 415 lag columns generated by `F.lag`. At 1.6 M rows this is a wide but entirely tractable shuffle — provided it is partitioned by `patient_id` so `F.lag` never crosses a partition boundary (which `Window.partitionBy` guarantees).

### 11.3 Model training — three options

| Option | Approach | Pros | Cons |
|---|---|---|---|
| **A. Keep XGBoost single-node** | Spark does ETL → write Parquet → driver/edge node trains with existing code | **Zero ML risk.** The verified custom objective, utility scorer, and threshold logic are untouched. | Training does not scale past one machine's RAM. |
| **B. `xgboost.spark.SparkXGBClassifier`** | Distributed XGBoost on Spark | Scales; stays in the XGBoost family | **The custom weighted-logloss objective is the blocker.** It would need re-expression as `scale_pos_weight` or per-row `weight_col`, which is *not* numerically identical. Requires re-validation of the whole model. |
| **C. Spark ML `GBTClassifier`** | Native MLlib | Fully native, no extra dependency | Different algorithm, different hyperparameters, no custom objective, no early stopping on a custom metric. **Effectively a new model** requiring full re-baselining. |

**Recommendation: A first, then B.** Option A delivers the scalability win where the bottleneck actually is (feature engineering — see §4.3, where the top 5 bottlenecks are all ETL) while preserving every verified ML property. Option B is a separate, later decision that must be gated on a model-equivalence study.

---

## 12. Batch vs streaming analysis

### 12.1 Classification of current components

**A. Naturally batch** (keep batch)

| Component | Why |
|---|---|
| `batch_detector.py` | Whole-file checksums are inherently a batch concept |
| `bronze_pipeline.py` | File copy / archive extraction |
| `gold_pipeline.py` | Cumulative dataset assembly + versioning |
| `cv_search.py`, `trainer.py` | Multi-pass over the full corpus, by definition |
| `evaluator.py` | Requires the complete labelled hold-out set |
| `dataset_registry.py`, `model_registry.py` | Versioning events, not streams |
| `utility.py` | Needs each patient's **complete** stay to locate `t_sepsis` |

**B. Could become streaming**

| Component | Why | Difficulty |
|---|---|---|
| `_read_patient` / silver parsing | Per-record parse + rename; stateless | **Low** |
| `filter_absolute_outliers` | Pure row-wise | **Low** |
| `add_partial_qsofa`, `add_news`, `add_etco2_mask` | Pure row-wise, no history | **Low** |
| `validate_patient_df` (row-level parts) | Schema/type checks are per-record | **Low** |
| `forward_fill_impute` | Needs only the **last non-null per patient** — a bounded, tiny state | **Medium** |
| `add_delta_features` | Needs only the **previous row per patient** | **Medium** |
| `add_moving_features` (w=6) | Needs a bounded 6-row-per-patient ring buffer | **Medium** |
| `add_lookback` (5 h) | Needs a bounded 5-row-per-patient buffer | **Medium** |
| **`add_expanding_features`** | Needs `mean`/`min`/`max` **since admission** — unbounded in time, but **O(1) state per patient** if kept as running aggregates (count+sum for mean; running min/max) | **High** (requires rewriting from a pandas idiom into an incremental accumulator) |
| `transform_patients` standardisation | Pure arithmetic with frozen constants | **Low** |
| `TeamV1Pipeline.predict_patient` | Model scoring is stateless given the feature vector | **Low** |
| `log_prediction` | Append-only event emission | **Low** |
| `get_escalation_tier` | Pure function | **Low** |

**C. Should remain offline**

| Component | Why |
|---|---|
| Hyperparameter search | Many full passes |
| Preprocessor **fitting** (`fit_preprocessor`) | Global statistics; must be frozen for serving. **Fitting online would be a leakage vector.** |
| Threshold selection | Requires pooled OOF predictions |
| `GroupKFold` CV | Needs the full patient population |
| SHAP / XAI notebooks | Exploratory |
| Model registration & promotion | Deliberate, gated, human-reviewable events |

### 12.2 Target offline architecture

```
data/incoming (or Kafka topic "icu.raw" archived to HDFS)
        │
        ▼
HDFS  /lake/bronze/<batch_id>/            ← raw landing, immutable
        │   PySpark: read with explicit StructType, FAILFAST
        ▼
HDFS  /lake/silver/<batch_id>/            ← Parquet, partitioned by ingest_date
        │   alias rename, outlier→null, patient_id extraction,
        │   monotonicity/dup checks as Window expressions (no Python loop)
        ▼
    Quality gate (Spark aggregations)  ──fail──▶ /lake/quarantine/<batch_id>/
        │ pass                                    ▲
        ▼                                         │ (the quarantine dir already
HDFS  /lake/gold/<dataset_version>/                 exists but is never written —
        │   MERGE INTO (Delta) or left_anti+union   this is where it gets used)
        │   features.parquet + patient_manifest.parquet
        ▼
    PySpark feature engineering (Window-based; fold-scoped preprocessor)
        │
        ▼
    Model training  ── Option A: collect fold to driver → existing xgb.train
        │              Option B: SparkXGBClassifier (needs objective re-validation)
        ▼
    Model registry (unchanged JSON protocol, artifacts on HDFS)
        │
        ▼
    current_model.json  ← still the single handoff contract
```

### 12.3 Target online architecture

```
ICU monitors / EHR feed
        │  one JSON event per patient-hour
        ▼
Kafka topic "icu.vitals"   ← KEY = patient_id  (co-partitioning is mandatory:
        │                     it guarantees all of a patient's hours land in the
        │                     same partition, preserving per-patient ordering)
        ▼
Spark Structured Streaming
        │
        ├─ parse + schema enforcement        (stateless)
        ├─ outlier → null                    (stateless)
        ├─ qSOFA / NEWS / EtCO2 mask         (stateless)
        │
        ├─ flatMapGroupsWithState("patient_id", timeout=GracePeriod)
        │     ┌──────────── PER-PATIENT STATE (the hard part) ────────────┐
        │     │ last_non_null[40]        → forward fill                   │
        │     │ prev_row[5]              → delta_lag1h                    │
        │     │ ring_buffer[6][5]        → moving mean / var / slope      │
        │     │ ring_buffer[5][83]       → add_lookback                   │
        │     │ running_count, running_sum[5]  → expanding mean           │
        │     │ running_min[5], running_max[5] → expanding min/max        │
        │     └────────────────────────────────────────────────────────────┘
        │     state size ≈ O(1) per patient  (~1–2 KB)
        │     → for a 500-bed ICU: < 1 MB total. State is NOT the scaling problem.
        │
        ├─ standardise with FROZEN preprocessor.json broadcast constants
        ├─ score: broadcast xgb.Booster in a pandas_udf  →  sigmoid(margin)
        ├─ apply threshold + get_escalation_tier
        │
        ├──▶ Kafka topic "icu.sepsis.alerts"   (Elevated only)
        ├──▶ HDFS /lake/predictions/  (append, partitioned by date — replaces JSONL)
        └──▶ Dashboard (Streamlit reading the alert topic / prediction table)
```

### 12.4 The genuinely difficult parts

**① Expanding statistics are the only truly unbounded feature.** Every other feature has a fixed-size window. `add_expanding_features` covers admission→now. The saving grace: `mean`, `min`, `max` are all **incrementally computable in O(1) state** (count + sum; running min; running max). But the current code expresses them as `groupby.expanding()`, which **cannot** be translated mechanically — it must be rewritten as an accumulator inside `flatMapGroupsWithState`. This is the single largest code-rewrite item in the streaming migration.

**② State eviction requires a clinical decision, not a technical one.** When does a patient's state expire? On ICU discharge (not in the data stream), after N hours of silence, or never? Getting this wrong means either unbounded state growth or losing a patient's history mid-stay. **This needs a domain answer before any code is written.**

**③ Training/serving skew becomes a first-class risk.** Today, `TeamV1Pipeline` and `prepare_fold` call *literally the same functions* — skew is structurally impossible. A streaming reimplementation creates a **second, independent implementation** of every feature. Mitigation: a mandatory parity test that replays a batch file through the streaming path and asserts feature-level equality against the batch path, extending the existing spirit of [tests/test_retraining_inference_contract.py](tests/test_retraining_inference_contract.py).

**④ Out-of-order and late events.** `ICULOS` is a sequence number, not event time (§3.1). Kafka guarantees ordering only *within a partition*, hence the mandatory `patient_id` key. Late or duplicate hours need an explicit policy — the current code simply **rejects** non-monotonic ICULOS ([validator.py:57](src/inference/validator.py#L57)), which is not a viable streaming strategy.

**⑤ `t_sepsis` is only knowable retrospectively.** The utility score locates onset via `argmax(labels)` over the **complete** stay. Utility therefore **cannot** be computed in real time — it stays an offline evaluation metric. The streaming path can emit alerts but cannot score itself.

---

## 13. Reusability assessment

| Component | Files | Verdict | Rationale |
|---|---|---|---|
| **Utility / clinical scoring** | [training/utility.py](src/pipelines/training/utility.py) | **KEEP AS-IS** | Faithful Challenge-2019 implementation; pure numpy on per-patient arrays. Wrap in `applyInPandas` — do not rewrite. **Highest-value asset in the repo.** |
| **Clinical scores (qSOFA/NEWS)** | [feature_engineering.py:155-275](src/pipelines/processing/feature_engineering.py#L155-L275) | **KEEP WITH SMALL CHANGES** | Pure row-wise domain logic. Mechanical `np.select` → `F.when` translation. |
| **Escalation policy** | [inference/escalation.py](src/inference/escalation.py) | **KEEP AS-IS** | Pure function, no data dependency. |
| **Schema definition** | [shared/schema.py](src/shared/schema.py), [configs/data_schema.json](configs/data_schema.json) | **KEEP WITH SMALL CHANGES** | Add a Spark `StructType` derived from the same source of truth. |
| **Input validation (inference)** | [inference/validator.py](src/inference/validator.py) | **KEEP AS-IS** | Correct for single-patient upload; still needed for the UI. |
| **Data quality gate** | [validation/quality_gate.py](src/pipelines/validation/quality_gate.py) | **REFACTOR** | Checks are right; the **per-patient Python loop** (line 27-31) must become a Window expression. |
| **Cleaning (outliers)** | [cleaning.py:22](src/pipelines/processing/cleaning.py#L22) | **KEEP WITH SMALL CHANGES** | `PHYSIOLOGICAL_RANGES` is the asset; the pandas mechanics are 3 lines. |
| **Cleaning (ffill + age/gender)** | [cleaning.py:52-169](src/pipelines/processing/cleaning.py#L52-L169) | **REFACTOR** | Logic correct, implementation is `.loc`-based per-group mutation. Needs Window `last(ignorenulls)` + broadcast join. |
| **Rolling / expanding / delta** | [feature_engineering.py:36-152](src/pipelines/processing/feature_engineering.py#L36-L152) | **REFACTOR** | Semantics preserved; implementation → Window functions. |
| **`_rolling_slope`** | [feature_engineering.py:26](src/pipelines/processing/feature_engineering.py#L26) | **REPLACE** | `polyfit`-per-row is the #1 bottleneck. Replace with the closed-form OLS slope over window sums. |
| **`add_lookback`** | [feature_builder.py:34](src/pipelines/processing/feature_builder.py#L34) | **REPLACE** | Returns a bare numpy matrix in groupby order — the alignment bug of §3.4. Must become `F.lag` + `VectorAssembler` carrying keys and label as columns. |
| **Preprocessor fit/transform** | [processing/preprocessor.py](src/pipelines/processing/preprocessor.py) | **REFACTOR** | The **fit/transform split and JSON serialisation contract are excellent and must be preserved**; only the compute backend changes. Watch the ddof/skew parity traps (§11.2). |
| **Data loading (silver)** | [silver_pipeline.py](src/pipelines/processing/silver_pipeline.py) | **REFACTOR** | Per-file loop + concat → single Spark directory read. Keep every validation rule. |
| **Gold merge** | [gold_pipeline.py](src/pipelines/processing/gold_pipeline.py) | **REFACTOR** | Replace-on-overlap → `MERGE INTO` / `left_anti`+`union`. Eliminates the full-history rewrite (bottleneck #2). |
| **Bronze ingestion** | [bronze_pipeline.py](src/pipelines/ingestion/bronze_pipeline.py) | **KEEP WITH SMALL CHANGES** | Zip-slip guard is correct and tested; just change the destination to HDFS. |
| **Batch detector** | [ingestion/batch_detector.py](src/pipelines/ingestion/batch_detector.py) | **KEEP WITH SMALL CHANGES** | Or retire in favour of Delta/Iceberg transactions. |
| **CV search** | [training/cv_search.py](src/pipelines/training/cv_search.py) | **REFACTOR** | Keep the search→finalize→threshold structure. Replace `GroupKFold` with a deterministic hash-mod fold column. |
| **Trainer** | [training/trainer.py](src/pipelines/training/trainer.py) | **KEEP WITH SMALL CHANGES** (Option A) / **REFACTOR** (Option B) | See §11.3. |
| **Objectives** | [training/objectives.py](src/pipelines/training/objectives.py) | **KEEP AS-IS** | Pure numpy. But `sigmoid` should move to `shared/` so serving no longer imports a training module (already flagged in `docs/REPORT.md`). |
| **Metrics / evaluator** | [training/evaluator.py](src/pipelines/training/evaluator.py) | **KEEP WITH SMALL CHANGES** | Metric set is complete and correct. Add a per-source scope once `classify_source` is real. |
| **Performance gate** | [validation/performance_gate.py](src/pipelines/validation/performance_gate.py) | **KEEP WITH SMALL CHANGES — then WIRE IT** | Logic is fine. Needs the `performance_gate` block added to `configs/retraining.yaml` **and** a frozen test set (§7.3) before it can mean anything. |
| **Model registry** | [registry/model_registry.py](src/pipelines/registry/model_registry.py) | **KEEP AS-IS** | Atomic, validated, format-allowlisted. Genuinely good. Only the path root changes. |
| **Dataset registry** | [registry/dataset_registry.py](src/pipelines/registry/dataset_registry.py) | **KEEP WITH SMALL CHANGES** | Checksums a local file; needs an HDFS-aware read. |
| **Model loader** | [inference/loader.py](src/inference/loader.py) | **KEEP WITH SMALL CHANGES** | mtime caching will not work over HDFS/object storage — swap for version-string comparison. |
| **Predictor / pipeline registry** | [inference/predictor.py](src/inference/predictor.py) | **KEEP AS-IS** | The `PIPELINE_REGISTRY` dispatch is exactly the extension point a streaming pipeline should plug into. |
| **`SepsydPipeline`** | [inference/pipelines/sepsyd.py](src/inference/pipelines/sepsyd.py) | **KEEP AS-IS (as a reference baseline)** | O(T²) and not for production scale, but it is the reproducibility anchor. Do not "optimise" it. |
| **`TeamV1Pipeline`** | [inference/pipelines/team_v1.py](src/inference/pipelines/team_v1.py) | **KEEP WITH SMALL CHANGES** | Becomes the batch-scoring reference against which streaming parity is asserted. |
| **Streamlit UI** | [app/](app/) | **KEEP WITH SMALL CHANGES** | Visual layer is strong. Changes: read predictions from the lake/topic instead of JSONL; fix hard-coded "Sepsyd" copy; fix temp-file handling (**must-fix**). |
| **Narrative / LLM** | [src/narrative/](src/narrative/) | **KEEP AS-IS** | Cleanly isolated, fully optional, provider-abstracted, never blocks prediction. |
| **Prediction logging** | [inference/logger.py](src/inference/logger.py) | **REFACTOR** | Local JSONL does not survive a distributed deployment. → Kafka topic or partitioned Parquet. Add the *scores*, not just counts. |
| **Monitoring** | [inference/monitoring.py](src/inference/monitoring.py) | **REFACTOR** | Reads local JSONL; must read the lake. Add real drift metrics. |
| **Retraining DAG** | [dags/sepsis_retraining_dag.py](dags/sepsis_retraining_dag.py) | **REFACTOR** | Keep the 10-task topology as the contract. Replace in-task pandas with `SparkSubmitOperator` calls. **Fix the random split seed.** |
| **Tests** | [tests/](tests/) | **KEEP AND EXTEND** | The contract test is the template for everything the migration needs. |
| **Notebooks** | [notebooks/archive/](notebooks/archive/) | **REMOVE from the critical path** | `notebooks/README.md` already states archived notebooks are not guaranteed to run. Keep for provenance; exclude from the Big Data project scope. |
| **`vendor/`** | [vendor/sepsyd_original/](vendor/sepsyd_original/) | **KEEP AS-IS** | Third-party licensed baseline. Never modify. |

---

## 14. Technical debt / bugs / risks

> Ranked by severity. **None were fixed** — this is a read-only audit.

### CRITICAL

| # | Finding | Evidence | Impact |
|---|---|---|---|
| C1 | **Unconditional model promotion.** The DAG always overwrites `current_model.json` after a successful run, with no comparison against the incumbent. `performance_gate.py` exists, is tested, and is **never imported by the DAG**. Worse, `configs/retraining.yaml` has **no `performance_gate` key**, so wiring it naively raises `KeyError` at [performance_gate.py:12](src/pipelines/validation/performance_gate.py#L12). Its test passes only against a local stub config ([test_performance_gate.py:6](tests/test_performance_gate.py#L6)). | [dag:197-218](dags/sepsis_retraining_dag.py#L197-L218) | A degraded model reaches the clinical UI automatically. **The existence of a tested gate file creates a false impression that promotion is protected.** |
| C2 | **No rollback mechanism.** Nothing reverts `current_model.json`. Old versions remain on disk, so recovery is possible — but only by hand-editing JSON in production. | [registry/model_registry.py](src/pipelines/registry/model_registry.py) | Combined with C1: an unnoticed regression has no automated recovery path. |

### HIGH

| # | Finding | Evidence | Impact |
|---|---|---|---|
| H1 | **`add_lookback` silently misaligns X and y when patient rows are not contiguous.** Features are built in groupby order, labels read in frame order. Demonstrated reproducible in §3.4. Dormant today (gold sorts); **activated by any Spark shuffle**. | [feature_builder.py:43-55](src/pipelines/processing/feature_builder.py#L43-L55) vs [ml_adapter.py:25,32](src/pipelines/training/ml_adapter.py#L25) | Silent training-data corruption. No exception, no warning. **The single highest-risk item for the proposed migration.** |
| H2 | **Non-reproducible, non-comparable test splits.** `secrets.randbelow(2**32)` per run. Every model version is evaluated on a *different* test set. | [dag:137](dags/sepsis_retraining_dag.py#L137) | Runs cannot be reproduced; cross-version metrics are not commensurable; **C1 cannot be fixed correctly until this is.** |
| H3 | **Concurrent uploads collide via fixed-name temp files in the CWD.** `_tmp_upload{suffix}` and `_tmp_watchlist_{idx}{suffix}` are relative paths that do not vary per session. | [upload.py:45-46](app/components/upload.py#L45-L46), [2_unit_watchlist.py:47](app/pages/2_unit_watchlist.py#L47) | **Patient A can be scored on patient B's uploaded data.** Patient-safety defect in a multi-user Streamlit deployment. |
| H4 | **Uncalibrated probabilities displayed as clinical percentages.** `positive_weight=40` in a custom objective guarantees miscalibration; the UI renders `risk_score` as `34.0%` on a 0–100 % axis. | [objectives.py:15](src/pipelines/training/objectives.py#L15), [results_view.py:74](app/components/results_view.py#L74) | Clinicians read a number that does not mean what it appears to mean. No calibration layer exists. |
| H5 | **Full dataset in RAM at multiple points; gold rewrites entire history every run.** `load_raw_patients`, `build_gold`, `cross_validate` all materialise everything; `prepare_fold` holds `X_train`+`X_valid` simultaneously (~6–7 GB/fold at full scale, ×19 folds). | §4.2 | Hard ceiling on dataset growth. **This is the core motivation for the Big Data migration.** |
| H6 | **Training and serving defaults are different model families.** The repo serves `sepsyd`; the DAG produces `team_v1`. `artifacts/models/v1/` is missing 6 of 9 `REQUIRED_ARTIFACTS`, confirming the DAG has never promoted here. | [artifacts/current_model.json](artifacts/current_model.json) | The production path is effectively **untested end-to-end on real data**. All `team_v1` evidence comes from synthetic-model unit tests. |

### MEDIUM

| # | Finding | Evidence |
|---|---|---|
| M1 | **`_rolling_slope` is pathologically slow** — `np.polyfit` per row per column via `.apply(raw=False)`; ~8 M Python callbacks at full scale. | [feature_engineering.py:26,69](src/pipelines/processing/feature_engineering.py#L26) |
| M2 | **Duplicated escalation logic.** `get_escalation_tier` (UI) and `_risk_status` (narrative) independently reimplement Low/Watch/Elevated with duplicated 0.6/1.0 constants. | [escalation.py:55](src/inference/escalation.py#L55), [context.py:10](src/narrative/context.py#L10) |
| M3 | **UI hard-codes "Sepsyd" regardless of the active pipeline.** | [1_predict.py:92](app/pages/1_predict.py#L92), [streamlit_app.py:76](app/streamlit_app.py#L76) |
| M4 | **Serving imports training code.** `team_v1.py` imports `src.pipelines.training.objectives` solely for `sigmoid`, dragging CV/objective code into the serving process. Already identified in `docs/REPORT.md` §8.2. | [team_v1.py:12](src/inference/pipelines/team_v1.py#L12) |
| M5 | **Config keys that nothing reads.** `remaining_missing_policy`, `freeze_log_columns_after_bootstrap`, `tie_break_metric` (dead — exact-float AUPRC ties never occur), `selection_metric`, `lookback_padding` is read but `objective: "weighted_logloss"` and `model.type` are not. | [configs/retraining.yaml](configs/retraining.yaml) vs grep |
| M6 | **`classify_source` is a stub** returning `"all"` unconditionally, so the `source` column and `valid_sources` plumbing are inert; per-hospital evaluation is impossible. | [silver_pipeline.py:13-15](src/pipelines/processing/silver_pipeline.py#L13-L15) |
| M7 | **`data/quarantine/` is never written to.** `require_quality` raises; nothing moves the bad batch. The directory and its `.gitkeep` imply a capability that does not exist. | grep: no writer |
| M8 | **Redundant validation.** `validate_patient_df` runs in `upload.py:60` and again in `run_prediction:28`. Harmless but wasteful, and it means the UI's displayed validation may be from a different call than the one that gated prediction. | [upload.py:60](app/components/upload.py#L60), [predictor.py:28](src/inference/predictor.py#L28) |
| M9 | **Masking is 1 column where the baseline used 40.** Given >90 % lab missingness, discarding missingness indicators likely costs real signal versus the reproduced baseline. | §3.2 |
| M10 | **Prediction log has no rotation or retention**, and exposes `patient_id` + `input_file` to any UI visitor. | [logger.py](src/inference/logger.py), [3_model_monitoring.py:74](app/pages/3_model_monitoring.py#L74) |
| M11 | **`except Exception: pass`** hides secret-loading misconfiguration. | [narrative/config.py:36-37](src/narrative/config.py#L36-L37) |
| M12 | **Log-column selection bleeds across CV folds** (fold 0's choice frozen for all folds). Minor leakage; see §3.4 Concern 1. | [cv_search.py:39-48](src/pipelines/training/cv_search.py#L39-L48) |

### LOW

| # | Finding | Evidence |
|---|---|---|
| L1 | **`altair` imported but not declared** in `requirements.txt`. | [results_view.py:5](app/components/results_view.py#L5) |
| L2 | **`lightgbm` declared but unused** by `src/`/`app/` (notebook-only). | grep |
| L3 | **README documents directories that no longer exist** — `original/` (now `vendor/sepsyd_original/`), `reproduce/` (now `notebooks/reproduction/`), and links `DATASET_OVERVIEW.md` at the repo root where it lives at `docs/`. | [README.md](README.md) |
| L4 | **`docs/REPORT.md` is itself stale.** Its §8 item 3 claims `requirements.txt` declares `fastapi/starlette/svcs/cadwyn` — **none are present**. Item 5 claims `artifacts/models/v1/model.pkl` exists — **it does not** (only 3 files). [VERIFIED by direct listing.] | [docs/REPORT.md](docs/REPORT.md) |
| L5 | **`artifacts/models/README.md` documents `model_v1/`** while the actual directory is `v1/`. | listing |
| L6 | **No CI, no lint, no pre-commit, no Makefile.** | no `.github/` |
| L7 | **`(age, gender)` NaN keys become permanently dead entries** in the serialised lookup table (`nan != nan`). | [preprocessor.py:33-36](src/pipelines/processing/preprocessor.py#L33-L36) |
| L8 | **Mixed documentation language** — Vietnamese docs, English code/docstrings. |
| L9 | **UI threshold falls back to 0.5** when the manifest fails to load, drawing a misleading threshold line. | [1_predict.py:28](app/pages/1_predict.py#L28) |
| L10 | **`joblib` (pickle) used for `cv_result`** — the only unsafe-deserialisation artifact. Contained within the DAG, never loaded by serving, so exposure is minimal. | [dag:164-179](dags/sepsis_retraining_dag.py#L164-L179) |

---

## 15. Test coverage

### 15.1 Existing tests — 11 files

| File | What it verifies |
|---|---|
| [test_dag.py](tests/test_dag.py) | DAG source defines exactly the 10 expected `@task` functions (via AST, no Airflow needed); DAG imports cleanly under Airflow 3; linear topology; uniform retry policy; `catchup=False`, `max_active_runs=1`, start date |
| [test_ingestion.py](tests/test_ingestion.py) | Empty incoming → `no_data`; checksum dedupe → `skipped_duplicate`; bronze file copy fidelity; **zip-slip rejection** |
| [test_quality_gate.py](tests/test_quality_gate.py) | Valid frame passes with correct `n_patients`/`sepsis_patient_rate`; duplicate `(patient_id, ICULOS)` fails and `require_quality` raises; non-binary label fails |
| [test_feature_builder.py](tests/test_feature_builder.py) | **`add_lookback` never crosses a patient boundary** — exact matrix equality assertion |
| [test_performance_gate.py](tests/test_performance_gate.py) | Accepts a candidate within tolerance; explains both regression reasons. ⚠️ **Against a local stub config, not the project config** |
| [test_registry.py](tests/test_registry.py) | Dataset version increment, `sha256` manifest checksum, duplicate registration refused; model register + promote writes correct manifest fields |
| [test_validator.py](tests/test_validator.py) | Valid patient passes; missing column, empty file, non-monotonic ICULOS, duplicate ICULOS all fail |
| [test_prediction.py](tests/test_prediction.py) | `patient_id` from filename; `SepsisLabel` dropped; end-to-end prediction shape/columns/range; **exact regression pin `risk_score[-1] ≈ 0.3403175175`**; missing manifest raises |
| [test_team_v1_pipeline.py](tests/test_team_v1_pipeline.py) | A synthetic `team_v1` artifact loads and scores through the full public path |
| [test_retraining_inference_contract.py](tests/test_retraining_inference_contract.py) | **train → evaluate → register → promote → predict** on a synthetic frame using the **real project config** |
| [test_narrative.py](tests/test_narrative.py) | Summary aggregation (peak/latest/elevated/status/trend); Vietnamese template; template provider selection; empty input raises |

### 15.2 Strengths

- **[test_retraining_inference_contract.py](tests/test_retraining_inference_contract.py) is the standout.** It exercises the real `load_config()`/`load_schema()` and proves that a DAG-produced artifact is loadable and scoreable by the serving layer. This is precisely the training/serving-parity guarantee most ML repos lack — and it is the template to extend for any Spark migration.
- The exact-value pin in `test_prediction.py:45` is a genuine numerical regression guard on the Sepsyd path.
- Security-relevant behaviour (zip-slip) is tested.
- Tests are fast — no full XGBoost training runs.

### 15.3 Gaps

| Untested area | Risk |
|---|---|
| **`app/` entirely** — pages, components, upload, results view, bundle checklist | **HIGH** — this includes the temp-file collision (H3) |
| **`src/inference/cli.py`** | MEDIUM — the documented offline entry point |
| **`src/inference/logger.py`, `monitoring.py`** | MEDIUM — the audit trail is unverified |
| **`src/inference/escalation.py`** | MEDIUM — tier boundaries and the `threshold == 0` guard are untested |
| **`src/pipelines/processing/feature_engineering.py`** | **HIGH** — see below |
| **`src/pipelines/processing/cleaning.py`** | HIGH — ffill and age/gender fallback untested |
| **`src/pipelines/processing/preprocessor.py`** | HIGH — fit/transform, signed-log, ddof, `from_dict` round-trip untested |
| **`src/pipelines/training/utility.py`** | **HIGH** — the official scoring function has **zero tests** |
| **`src/pipelines/training/cv_search.py`** | HIGH — fold logic, frozen log columns, model selection untested |
| **`src/pipelines/processing/gold_pipeline.py`** | MEDIUM — replace-on-overlap merge untested |
| **`src/narrative/providers.py`** (Gemini/Groq paths) | LOW — external I/O |

### 15.4 The three questions asked specifically

**Is training/inference parity tested?**
**Partially — structurally yes, numerically no.** `test_retraining_inference_contract.py` proves the artifact *contract* holds (a trained model can be promoted and used). But **no test asserts that the same input produces the same features or the same score through the training path and the inference path.** Since both currently call identical functions, skew is structurally impossible today — which is exactly why no test was needed. **The moment a second implementation exists (Spark, streaming), this becomes the most important missing test in the repository.**

**Are feature calculations tested?**
**Almost not at all.** Only `add_lookback` has a test ([test_feature_builder.py](tests/test_feature_builder.py)). There is **no test** for rolling mean/var/slope, delta, expanding mean/min/max, qSOFA, NEWS, or the EtCO2 mask — i.e. **42 of the 43 engineered columns are untested.** Given §11.2's parity traps (ddof, skew bias, `percentile_approx`), this is the largest concrete blocker to a safe migration: **there is no golden reference to migrate against.**

**Is temporal leakage tested?**
**Only for lookback.** `test_lookback_never_crosses_patient_boundary` verifies that lags are backward-looking and patient-bounded. There is **no test** asserting that:
- rolling/expanding windows are trailing (no future data),
- the preprocessor is fitted on train folds only,
- `GroupKFold` produces disjoint patient sets,
- inference at hour *t* is unaffected by rows after *t*.

The last one is directly testable and cheap: truncate a patient file at hour *t*, score it, and assert `risk_score[t]` equals the value obtained from scoring the full file. **That single test would lock in the most important clinical-safety property of the whole system**, and would immediately catch any streaming implementation that accidentally peeks forward.

---

## 16. Final gap analysis

| Capability | Current state | Evidence | Needed for Big Data project | Priority |
|---|---|---|---|---|
| **Data ingestion** | PARTIAL — file-drop batch detection with checksum dedupe; no streaming, no API | [batch_detector.py](src/pipelines/ingestion/batch_detector.py) | Kafka producer/consumer; keep checksum dedupe for batch backfill | **P1** |
| **HDFS** | **NOT PRESENT** — all paths are local `pathlib.Path` under `PROJECT_ROOT` | [shared/paths.py](src/shared/paths.py), [pipelines/config.py](src/pipelines/config.py) | HDFS (or object store) as the lake substrate; path abstraction already centralised, which helps | **P0** |
| **Bronze/Silver/Gold** | **IMPLEMENTED (single-node)** — real medallion contracts, Parquet at Silver/Gold | [silver_pipeline.py](src/pipelines/processing/silver_pipeline.py), [gold_pipeline.py](src/pipelines/processing/gold_pipeline.py) | Same layout on HDFS; add partitioning; activate the unused `quarantine/` | **P1** |
| **PySpark ETL** | **NOT PRESENT** | 0 matches | Port silver + quality gate first (the least risky, highest-ratio win) | **P0** |
| **Distributed feature engineering** | **NOT PRESENT** — pandas `groupby.transform` with Python lambdas | [feature_engineering.py](src/pipelines/processing/feature_engineering.py) | Window functions; closed-form slope; **parity harness mandatory** | **P0** |
| **Kafka** | **NOT PRESENT** | 0 matches | Topic keyed by `patient_id` (co-partitioning is required for ordering) | **P2** |
| **Spark Structured Streaming** | **NOT PRESENT** | 0 matches | `flatMapGroupsWithState` for per-patient rolling state | **P2** |
| **Batch training** | **IMPLEMENTED (single-node)** — GroupKFold, custom objective, utility threshold | [cv_search.py](src/pipelines/training/cv_search.py), [trainer.py](src/pipelines/training/trainer.py) | Keep the ML logic; feed it from Spark (Option A) before considering distributed XGBoost | **P2** |
| **Model registry** | **IMPLEMENTED** — atomic JSON pointer, 9 required artifacts, format allowlist | [model_registry.py](src/pipelines/registry/model_registry.py) | Works as-is on a distributed FS; **wire the performance gate; add rollback** | **P1** |
| **Real-time inference** | **NOT PRESENT** — in-process, one-patient-per-request, synchronous | [predictor.py](src/inference/predictor.py) | Broadcast booster + `pandas_udf` inside the streaming job | **P2** |
| **Dashboard** | **IMPLEMENTED (batch)** — 3 Streamlit pages, Altair charts, escalation, watchlist | [app/](app/) | Repoint from local JSONL to lake/topic; add auto-refresh | **P3** |
| **Logging** | **PARTIAL** — two JSONL sinks, no app logging, no rotation, counts-not-scores | [logger.py](src/inference/logger.py) | Structured logging; predictions to a partitioned table so scores are recoverable | **P2** |
| **Monitoring** | **PARTIAL** — alert-volume proxy only; **no drift detection** | [monitoring.py](src/inference/monitoring.py) | Feature/prediction drift (PSI/KS); alerting | **P2** |
| **Scalability benchmark** | **NOT PRESENT** — no timing harness, no profiling, no baseline numbers anywhere | — | Required to *demonstrate* the Big Data thesis; **capture baselines before changing code** | **P0** |
| **Docker / deployment** | **NOT PRESENT** (only the vendored 2019 `Dockerfile`) | [vendor/sepsyd_original/Dockerfile](vendor/sepsyd_original/Dockerfile) | `docker-compose` for Kafka + Spark + HDFS + Airflow | **P1** |
| **Tests** | **PARTIAL** — 11 files; excellent contract test; **42/43 features untested**, utility untested, no leakage test beyond lookback | [tests/](tests/) | Golden-reference feature tests **before** migrating; parity harness | **P0** |

---

## 17. Recommended migration roadmap

> Derived strictly from the audit findings above. **Nothing was implemented.**

### Phase 0 — Preserve and validate the baseline *(prerequisite for everything)*

| | |
|---|---|
| **Objective** | Create the golden reference and the measuring stick. **Change no behaviour.** |
| **Reuses** | The entire existing pipeline, unchanged |
| **New** | (a) Golden-reference feature tests for all 43 engineered columns and the preprocessor, pinned on committed sample patients; (b) a leakage test asserting that truncating a patient at hour *t* yields the same `risk_score[t]` as scoring the full stay; (c) unit tests for `prediction_utility` / `normalized_utility` against hand-computed values; (d) a timing harness recording wall-clock and peak RSS for silver → gold → `prepare_fold` → train, at 1 k / 10 k / 40 k patients |
| **Files affected** | `tests/` only (new files) |
| **Dependencies** | Access to the full 40,336-patient corpus |
| **Risks** | Benchmarks may not fit on the dev machine at full scale — that is itself a finding worth recording |
| **Acceptance** | Golden tests green and committed; a baseline benchmark table exists; the leakage test passes on both `sepsyd` and `team_v1` |

> **This phase is non-negotiable.** §15.4 establishes that 42 of 43 features have no test. Migrating them to Spark without a golden reference means any numerical drift (§11.2) is undetectable.

### Phase 0.5 — Fix the correctness blockers *(small, high-value, pre-migration)*

| | |
|---|---|
| **Objective** | Remove the defects that would become silent corruption under distribution |
| **Reuses** | Everything |
| **New** | (a) Make `add_lookback` order-safe — return keys alongside features, or assert contiguity (**H1**); (b) freeze a versioned hold-out test set and make the split seed configurable (**H2**); (c) `tempfile.NamedTemporaryFile` in the UI (**H3**); (d) add the `performance_gate` block to `configs/retraining.yaml` and wire the gate into `register_and_promote`, plus a rollback task (**C1/C2**) |
| **Files affected** | `feature_builder.py`, `ml_adapter.py`, `dags/sepsis_retraining_dag.py`, `configs/retraining.yaml`, `app/components/upload.py`, `app/pages/2_unit_watchlist.py` |
| **Dependencies** | Phase 0 tests must exist first, to prove these changes alter nothing else |
| **Risks** | Wiring the gate changes promotion behaviour — `docs/PRODUCTION_STRUCTURE_PROPOSAL.md` already flags this as needing its own review |
| **Acceptance** | H1 reproduction case now raises or aligns correctly; two consecutive DAG runs on identical data produce identical splits; a deliberately-degraded candidate is refused promotion |

### Phase 1 — HDFS / data lake substrate

| | |
|---|---|
| **Objective** | Move the lake off the local filesystem with **no logic change** |
| **Reuses** | All medallion code, the registry protocol, `configs/retraining.yaml` |
| **New** | HDFS (or MinIO) in `docker-compose`; an `fsspec`-style path abstraction |
| **Files affected** | `src/shared/paths.py`, `src/pipelines/config.py` (`resolve_project_path`) — both already centralise path handling, which makes this cheap |
| **Dependencies** | Phase 0 |
| **Risks** | `ModelLoader`'s **mtime-based cache does not work over HDFS/object storage** ([loader.py:97](src/inference/loader.py#L97)) — must switch to version-string comparison |
| **Acceptance** | A full DAG run completes end-to-end with all data on HDFS; golden tests still green |

### Phase 2 — PySpark batch ETL (Bronze → Silver → Quality → Gold)

| | |
|---|---|
| **Objective** | Replace pandas ingestion with Spark; keep every validation rule |
| **Reuses** | All quality rules, `configs/data_schema.json`, the medallion contracts |
| **New** | `SparkSession` management; explicit `StructType`; Window-based monotonicity/duplicate checks; `left_anti`+`union` (or Delta `MERGE`) for gold |
| **Files affected** | `silver_pipeline.py`, `gold_pipeline.py`, `quality_gate.py`, DAG tasks → `SparkSubmitOperator` |
| **Dependencies** | Phases 0–1 |
| **Risks** | Losing a validation rule in translation; **finally activate `data/quarantine/`** (M7) |
| **Acceptance** | Spark silver output is byte-equivalent (modulo column order) to the pandas output on the benchmark corpus; every quality-gate test still passes; gold no longer rewrites full history |

### Phase 3 — Distributed feature engineering

| | |
|---|---|
| **Objective** | Port the 43 engineered features + lookback to Spark Window functions |
| **Reuses** | All feature *semantics*; qSOFA/NEWS rules verbatim; the preprocessor fit/transform contract |
| **New** | Window-based rolling/expanding/delta; **closed-form OLS slope** (replacing `polyfit`, M1); `F.lag`+`VectorAssembler` lookback; a **pandas-vs-Spark parity harness** |
| **Files affected** | `feature_engineering.py`, `feature_builder.py`, `preprocessor.py`, `ml_adapter.py` |
| **Dependencies** | Phases 0–2. **Phase 0.5 item (a) is mandatory here** |
| **Risks** | **The highest-risk phase.** ddof/skew/median parity traps (§11.2); the H1 alignment bug activating under shuffle |
| **Acceptance** | Parity harness shows max absolute difference below an agreed tolerance for all 415 features on the benchmark corpus; a model trained on Spark features scores within noise of the pandas baseline |

### Phase 4 — Kafka ingestion

| | |
|---|---|
| **Objective** | Introduce a real-time transport alongside (not replacing) batch |
| **Reuses** | Schema, row-level validation |
| **New** | Kafka in `docker-compose`; topic `icu.vitals` **keyed by `patient_id`**; a replay producer that streams existing `.psv` files hour-by-hour; a raw-archive sink to bronze |
| **Files affected** | New `src/streaming/` package; no change to existing modules |
| **Dependencies** | Phase 1 |
| **Risks** | Wrong partitioning key destroys per-patient ordering — **`patient_id` keying is mandatory, not optional**; `ICULOS` is not event time (§3.1) |
| **Acceptance** | Replaying the full corpus through Kafka and landing it in bronze reproduces the batch bronze exactly |

### Phase 5 — Spark Structured Streaming with per-patient state

| | |
|---|---|
| **Objective** | Compute features incrementally in the stream |
| **Reuses** | Feature *semantics* from Phase 3; frozen `preprocessor.json` constants |
| **New** | `flatMapGroupsWithState` holding the per-patient state described in §12.3; **incremental accumulators for expanding stats**; a state-eviction policy |
| **Files affected** | `src/streaming/` |
| **Dependencies** | Phases 3–4 |
| **Risks** | **The hardest phase.** Expanding statistics must be rewritten, not translated (§12.4 ①); state eviction needs a clinical decision (②); **a second feature implementation now exists, so training/serving skew becomes possible for the first time** (③) |
| **Acceptance** | **Streaming features match batch features row-for-row** when the same patient is replayed — this is the gate, and it is the test §15.4 identifies as missing |

### Phase 6 — Model serving and alerting in the stream

| | |
|---|---|
| **Objective** | Score in the stream and emit alerts |
| **Reuses** | `ModelLoader`, `PIPELINE_REGISTRY`, `escalation.py`, `threshold.json` — all directly |
| **New** | Broadcast booster + `pandas_udf`; `icu.sepsis.alerts` topic; predictions to a partitioned lake table (replacing JSONL, M10) |
| **Files affected** | `src/streaming/`, `src/inference/logger.py`, `monitoring.py` |
| **Dependencies** | Phase 5 |
| **Risks** | Model hot-reload in a running stream; mtime caching already broken by Phase 1 |
| **Acceptance** | Streamed scores match batch scores for the same patient within float tolerance; a promoted model is picked up without restarting the stream |

### Phase 7 — Dashboard integration

| | |
|---|---|
| **Objective** | Show live risk |
| **Reuses** | The entire Streamlit UI, Altair charts, escalation tiers, bundle checklist |
| **New** | Lake/topic-backed data source; auto-refresh; fix the hard-coded "Sepsyd" copy (M3); add authentication (§9.1) |
| **Files affected** | `app/pages/*`, `app/components/*`, `src/inference/monitoring.py` |
| **Dependencies** | Phase 6 |
| **Risks** | Low — the UI is already cleanly separated from inference |
| **Acceptance** | The watchlist reflects streamed patients within one refresh interval |

### Phase 8 — Scalability benchmark

| | |
|---|---|
| **Objective** | **Prove the thesis with numbers.** This is the deliverable that makes it a Big Data project rather than a rewrite. |
| **Reuses** | The Phase 0 timing harness |
| **New** | Scaling curves across 1/2/4/8 executors at 10 k/40 k/synthetically-multiplied patients; streaming throughput and end-to-end latency; state-size growth vs patient count |
| **Files affected** | `benchmarks/` (new) |
| **Dependencies** | Phases 0–6 |
| **Risks** | A single-machine Docker cluster may not show clean speedup — **report honestly**; note that at 1.6 M rows the dataset is genuinely *medium* data, and Spark overhead may dominate at small scale |
| **Acceptance** | Documented curves with the baseline from Phase 0 as the reference point; an explicit, evidence-based statement of where distribution starts to pay for itself |

---

## 18. Executive summary

### Current state

The repository implements a **working, single-machine early-sepsis-warning prototype** built on PhysioNet/CinC 2019 data. It does three things today:

1. **Serves predictions** through a polished 3-page Streamlit app — upload a patient `.psv`, get an hourly sepsis risk trajectory with Low/Watch/Elevated escalation tiers, an Hour-1 Sepsis Bundle checklist, and an auto-generated LLM narrative.
2. **Retrains on schedule** via a complete Airflow 3 DAG: batch detection → Bronze → Silver → quality gate → Gold → patient-grouped CV → train → evaluate → register → promote.
3. **Reproduces a published baseline** — the Sepsyd CinC 2019 model, vendored and converted to portable XGBoost JSON.

**The most important caveat:** the model it actually serves is the **vendored 2019 baseline** (`pipeline: "sepsyd"`), not the model the DAG produces (`team_v1`). `artifacts/models/v1/` holds only 3 of the 9 artifacts a DAG-produced model would have — **the retraining pipeline has never successfully promoted a model in this repository.** Everything known about `team_v1` comes from unit tests with synthetic models.

### Architecture

Two loops joined by exactly one file:

```
BATCH  data/incoming → bronze → silver(parquet) → quality gate → gold(parquet)
            → GroupKFold CV → train(XGBoost) → evaluate → register
                                      │
                       artifacts/current_model.json   ← THE ONLY CONTRACT
                                      │
ONLINE  upload → validate → ModelLoader → PIPELINE_REGISTRY{sepsyd|team_v1}
            → per-ICU-hour risk → escalation tier → Altair chart + LLM narrative
            → JSONL prediction log → monitoring page
```

Everything is **local filesystem + pandas + in-process Python imports**. There is no network boundary anywhere in the system.

### What is already good

- **Leakage control is genuinely strong.** Patient-level `GroupKFold`; a patient-stratified train/test split; the preprocessor fitted per fold on training data only; Gold deliberately storing *unengineered* data with `prepared_features_are_fold_specific: true`. Someone thought carefully about this.
- **The official Challenge utility score is implemented faithfully** — correct parameters, correct per-patient normalization. This is domain knowledge that would be expensive to rebuild.
- **The training→serving contract is tested end-to-end** ([test_retraining_inference_contract.py](tests/test_retraining_inference_contract.py)) using the real project config. Most ML repos have nothing equivalent.
- **The artifact/registry protocol is production-grade** — atomic writes, a 9-file required-artifact check, an explicit ordered feature schema enforced at evaluation, model-format allowlisting, and a feature-count guard at inference.
- **Parquet throughout Silver and Gold** — the one asset that ports to Spark unchanged.
- **The medallion contracts are real**, not decorative. The layer boundaries are meaningful and would survive a substrate swap.
- **Clean separation of concerns** — `app/` holds no ML logic; `src/narrative/` is fully optional and never blocks prediction.

### What is missing for Big Data

**Everything in the proposed target architecture, except Parquet.**

Verified by exhaustive grep with every false positive manually checked: **zero** occurrences of Spark, PySpark, Spark SQL, Spark ML, Structured Streaming, Kafka, HDFS, Hadoop, Delta Lake, MLflow, Dask, Ray, Flink, or any distributed/object storage client. No Docker, no compose, no CI.

Present and reusable: **Parquet** (real), **Bronze/Silver/Gold** (real design, single-node substrate), **Airflow** (real DAG code, but **no deployment definition at all** — no `airflow.cfg`, no executor config, nothing that says *where* it runs).

The specific technical blockers, beyond simply "no Spark":

1. **No golden reference.** 42 of the 43 engineered features have no test. There is nothing to migrate *against*.
2. **Row-order dependence.** Nine operations assume patient rows are contiguous and sorted — an invariant Spark deliberately does not provide.
3. **No wall-clock timestamp.** `ICULOS` is a sequence number; Structured Streaming's watermarking assumes event time.
4. **No benchmark baseline.** Nothing in the repo measures anything, so improvement cannot be demonstrated.

### Top 5 risks

| # | Risk | Why it matters |
|---|---|---|
| **1** | **`add_lookback` silently misaligns features and labels when patient rows are not contiguous** ([feature_builder.py:43-55](src/pipelines/processing/feature_builder.py#L43-L55)). Dormant today only because `build_gold` sorts. **Reproduced during this audit.** | Any Spark `groupBy`/`repartition`/`join` activates it. Training would silently learn from scrambled labels — no exception, no warning, and a model that trains, evaluates, and promotes normally. **The single highest-risk item for the proposed migration.** |
| **2** | **Unconditional promotion with no rollback.** `performance_gate.py` exists and has green tests, but is never imported by the DAG — and `configs/retraining.yaml` has no `performance_gate` key, so wiring it naively raises `KeyError`. | A degraded model reaches the clinical UI automatically, with no automated recovery. **The tested-but-unwired file makes the system look protected when it is not** — exactly the gap between documented and enforced control. |
| **3** | **Non-reproducible, non-comparable evaluation.** A fresh `secrets.randbelow(2**32)` seed per run means every model version is scored on a different test set. | Runs cannot be reproduced, and cross-version metric comparison is invalid — so **risk #2 cannot be correctly fixed until this is**. |
| **4** | **Concurrent uploads collide.** Fixed-name temp files (`_tmp_upload{suffix}`) in the process CWD, not per-session. | Two simultaneous Streamlit users can have their uploads overwritten — **patient A scored on patient B's data**. A patient-safety defect, not merely a concurrency bug. |
| **5** | **Uncalibrated probabilities presented as clinical percentages.** `positive_weight=40` in a custom objective guarantees miscalibration; the UI renders `risk_score` as `34.0%` on a 0–100 % axis with no calibration layer. | Clinicians read a number that does not mean what it appears to mean. |

*(Runner-up, and the actual motivation for this project: the full dataset is loaded into RAM at five separate points, `build_gold` rewrites the entire accumulated history on every run, and `prepare_fold` peaks at ~6–7 GB **per fold across 19 folds**.)*

### Recommended first step

**Before changing any code, build the golden reference and the measuring stick (Phase 0).**

Concretely, in priority order:

1. **Pin the current behaviour.** Golden-reference tests for all 43 engineered columns and the preprocessor, on the committed sample patients. Right now `add_lookback` is the *only* tested feature — migrating the other 42 to Spark without a reference makes the numerical-parity traps of §11.2 (ddof, biased vs unbiased skew, `percentile_approx`) silently undetectable.

2. **Add the temporal-leakage test that does not exist.** Truncate a patient at hour *t*, score it, assert `risk_score[t]` matches the value from scoring the full stay. This is cheap, and it locks in the most important clinical-safety property of the entire system — and it would immediately catch any streaming implementation that peeks forward.

3. **Test the utility scorer.** It is the project's most valuable domain asset and has **zero** tests.

4. **Capture the baseline benchmark.** Wall-clock and peak RSS for silver → gold → `prepare_fold` → train at 1 k / 10 k / 40 k patients. Without this, Phase 8 has nothing to compare against, and the central claim of a "Big Data" project is unevidenced.

Then fix the four correctness blockers in Phase 0.5 — the order-safety of `add_lookback` especially — **before** any Spark code is written. Those defects are inexpensive to fix now and become genuinely dangerous under distribution.

**One framing note for the project proposal.** At roughly 1.5–1.6 M rows and ~1 GB, this dataset is honestly *medium* data, not Big Data — a well-optimised single machine can handle it, and Spark overhead may well dominate at this scale. That is not an argument against the project; it is an argument for **framing it accurately**. The defensible thesis is *architectural*: demonstrating a pipeline that scales horizontally, handles real-time patient streams, and survives data volumes a single machine cannot. Phase 8's honest benchmark curves — including any regions where Spark is *slower* — will make that case far better than an unsupported claim of speedup.

---

*End of audit. No source file was modified. The only file created is this report.*
