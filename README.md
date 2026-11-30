# Real-time Early Sepsis Prediction System from ICU Clinical Data

A research prototype that predicts sepsis risk hour by hour from ICU vital signs and laboratory values,
built as a Big Data system: an HDFS data lake, Apache Spark for batch and streaming, Kafka for event
transport, and an MLOps loop with MLflow and Airflow for model management and automated retraining.

> **Research prototype — not a medical device and not for clinical use.** Streaming is a replay of the
> retrospective PhysioNet 2019 corpus on a simulated clock, not a live bedside feed.

This repository is a final-term project for a university Big Data course. The project idea is taken from
[AIVIETNAM-AIO-PhamTien/Early-Sepsis-Prediction-from-ICU-Clinical-Data](https://github.com/AIVIETNAM-AIO-PhamTien/Early-Sepsis-Prediction-from-ICU-Clinical-Data),
whose team project this work extends (see [Attribution](#attribution-and-contributions)). Detailed reports are written in Vietnamese
(`docs/`); every number below comes from a file in `reports/` and was measured, not estimated.

---

## Contents

1. [Objectives](#objectives)
2. [Architecture](#architecture)
3. [Batch processing](#batch-processing)
4. [Real-time streaming](#real-time-streaming)
5. [Six models and MLflow](#six-models-and-mlflow)
6. [Delayed labels, retraining and champion promotion](#delayed-labels-retraining-and-champion-promotion)
7. [Results](#results)
8. [Installation and demo](#installation-and-demo)
9. [Limitations](#limitations)
10. [Attribution and contributions](#attribution-and-contributions)
11. [Data, third-party material and licensing](#data-third-party-material-and-licensing)

---

## Objectives

- Store and process the PhysioNet/CinC Challenge 2019 ICU corpus (40,336 patients, 1,552,210
  patient-hours) in a distributed data lake.
- Compute the same 415 time-window features in batch (Spark SQL window functions) and in streaming
  (per-patient state), and prove both give **bit-identical** predictions.
- Compare six learning algorithms under one leakage-safe evaluation protocol and manage them in a
  model registry.
- Close the MLOps loop: labels arrive late, an orchestrated job retrains, a challenger is promoted only
  if it beats the champion on a fixed cohort, and promotion can be rolled back.

## Architecture

![Architecture overview](docs/figures/architecture_overview.png)

<details>
<summary>Detailed component diagram</summary>

![System architecture](docs/figures/architecture_system.png)

</details>

| Layer | Technology | Role |
|---|---|---|
| Storage | HDFS 3.4.1 (1 NameNode, 2 DataNodes, replication 2), Parquet | Data lake, Medallion zones Bronze / Silver / Gold |
| Processing | Apache Spark 4.1.3 standalone (1 master, 2 workers) | Batch ETL, feature engineering, distributed inference, Structured Streaming |
| Messaging | Apache Kafka 3.9.1 (KRaft) | `icu.vitals` (no labels), `icu.outcomes` (delayed labels), `sepsis.alerts` |
| Model management | MLflow 3.11 (tracking + registry) | Six-model experiments, `sepsis_prediction_model` with `@champion` / `@previous_champion` |
| Orchestration | Apache Airflow 3.2.2 | Retraining DAG `sepsis_phase2_retraining` |
| Serving / UI | Streamlit 1.51 | Real-time pipeline and model-management pages |
| Deployment | Docker Compose (single physical machine) | Profiles: default (HDFS + Spark), `streaming` (Kafka), `jobs`, `mlops` |

The storage design is a **data lake** (HDFS + Parquet, Medallion layout); no lakehouse table format is
used. A Mermaid version of the diagram and the design decisions are in
[`docs/FINAL_SYSTEM_ARCHITECTURE.md`](docs/FINAL_SYSTEM_ARCHITECTURE.md).

## Batch processing

`PSV files → HDFS landing → Bronze (raw strings + lineage) → Silver (typed, NaN→NULL, key checks)
→ Gold (415 features = 83 columns × 5-hour lookback)`, computed with
`Window.partitionBy(patient_id).orderBy(ICULOS)` on the cluster.

- The Spark pipeline reproduces the frozen pandas reference **exactly** on the 8,067-patient hold-out:
  probabilities differ by 0; AUPRC 0.114861 and Utility 0.392627 match the reference.
- Phase 2 builds `gold/features_p2` with a preprocessor fitted **only on training patients**
  (1,552,210 rows in 398.8 s on the cluster) and exports immutable Parquet training snapshots from it.
- Champion batch inference uses `mapInPandas` with a broadcast model bundle: 308,792 rows in 44.3 s
  (XGBoost v1) and 35.2 s (CatBoost v2).

## Real-time streaming

A replay producer publishes the hourly records of held-back patients to `icu.vitals` on a simulated
clock with staggered admissions. Spark Structured Streaming (`applyInPandasWithState`) keeps per-patient
history, drops duplicates, handles late events, recomputes the 415 features, scores with the pinned
champion and raises an alert on the first threshold crossing.

- At start-up the job resolves `models:/sepsis_prediction_model@champion` to **one concrete version**,
  validates the feature contract, runs a smoke test and broadcasts it. A new champion is used only after
  a controlled restart. The model is identified by a deterministic content hash of the bundle files.
- The job prints `READY` once both queries have fixed their Kafka offsets; producers must start after it.
- Outputs go to HDFS (Bronze/Silver/Gold stream zones), to `sepsis.alerts`, and to a small Parquet copy
  read by the dashboard.

## Six models and MLflow

Algorithms: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost. All six
share one serving contract (`src/phase2/serving.py`): model + preprocessor + ordered 415-feature schema
+ threshold, so batch, streaming, evaluation and the dashboard compute probabilities identically.

**Training is single-node (native libraries), not distributed.** Training data comes from HDFS Gold via
Spark; the fit itself runs on one machine on a deterministic subset of 5,000 training patients.

Leakage-safe, patient-disjoint cohorts (stratified, seeded, SHA-256 checked):

| Cohort | Patients | Used for |
|---|---:|---|
| train | 18,152 (5,000-patient subset used for fitting) | model and preprocessor fitting |
| calibration | 3,027 | decision threshold (Utility), early stopping |
| promotion | 3,026 | champion selection and champion–challenger comparison |
| replay waves 1 / 2 | 4,032 / 4,032 | Kafka replay; delayed labels feed retraining |
| hold-out (`holdout_v1`, frozen) | 8,067 | one final evaluation only — never for fitting, tuning, thresholds or promotion |

## Delayed labels, retraining and champion promotion

- Labels never travel with vital signs. After an ICU episode ends (+6 simulated hours) the label is
  published on `icu.outcomes`, validated by an idempotent ledger (replay patients only, complete
  episodes, no duplicates).
- Airflow DAG: `discover_outcomes → check_eligibility → retrain_and_decide → publish_report`. A run is
  skipped (and the skip recorded) when fewer than 200 new labelled patients exist.
- A challenger is promoted only if it gains ≥ 0.002 AUPRC over the champion on the **same** promotion
  cohort while losing ≤ 0.01 Utility, and passes a smoke test. Rollback swaps `@champion` and
  `@previous_champion`.

## Results

All metrics: AUPRC = average precision; Utility = PhysioNet 2019 normalized utility. Single runs on one
machine; no confidence intervals.

**Six models, promotion cohort (3,026 patients / 114,798 hours), snapshot `cycle0`**
(`reports/phase2/model_comparison.csv`)

| Model | AUPRC | AUROC | Utility | F1 | Threshold |
|---|---:|---:|---:|---:|---:|
| **XGBoost** (initial champion, v1) | **0.0969** | 0.7952 | 0.3453 | 0.1184 | 0.400 |
| CatBoost | 0.0913 | 0.7787 | 0.3307 | 0.1146 | 0.375 |
| Random Forest | 0.0837 | 0.7719 | 0.3154 | 0.1343 | 0.325 |
| LightGBM | 0.0822 | 0.7730 | 0.2889 | 0.1192 | 0.400 |
| Logistic Regression | 0.0758 | 0.7333 | 0.2782 | 0.1089 | 0.600 |
| Decision Tree | 0.0607 | 0.6806 | 0.2736 | 0.1267 | 0.700 |

**Frozen hold-out, evaluated once after selection** (`reports/phase2/holdout_evaluation.json`):
XGBoost v1 AUPRC 0.1080 / AUROC 0.8124 / Utility 0.3600 — **below** the earlier reference model
(0.1149 / 0.8286 / 0.3926), which was trained on 32,269 patients instead of 5,000.

**Retraining** (`reports/phase2/retraining_summary.json`): cycle 1 (5,250 patients = 5,000 + 250 replay
patients with delayed labels) retrained all six algorithms; CatBoost reached AUPRC 0.1002 vs champion
0.0969 (+0.0032, Utility −0.0014) and was promoted to **v2**. Later runs were skipped (0 and 40 new
patients < 200). Rollback drill v2 → v1 → v2 succeeded. The gain is small and from a single run; it
demonstrates the mechanism, not a statistical claim about CatBoost.

**Streaming correctness**

| Run | Model | Patient-hours | Stream = batch | Alerts |
|---|---|---:|---|---:|
| Phase 1 cluster, with stop/restart | reference | 4,993 | 4,993 / 4,993 bit-identical | — |
| Phase 2 replay wave 1 | XGBoost v1 | 9,429 | 9,429 / 9,429 bit-identical | 236 |
| Final verification (2026-11-30) | CatBoost v2 | 1,436 (from 1,464 events, 28 duplicates dropped) | 1,436 / 1,436 bit-identical | 31 (= +31 Kafka offsets) |

**Scalability** — two separate experiments, not directly comparable (different dates, executor memory
and host load):

- Phase 1 (Silver → 415 features → frozen model, data replicated 1×–20×; `reports/bigdata/benchmark_summary.md`):
  versus single-process pandas (368.8 s at 1×, 1,697.4 s at 5×), Spark local[*] with 12 threads was
  4.0× / 8.0× faster and the 2-worker × 2-core Docker cluster 3.3× / 5.1× faster; Spark local[*]
  processed 31 million rows in 568 s. 40,336 small HDFS files read 177× slower than one file of the
  same size.
- Phase 2 resources (same 1× workload, 1 GB executors): 1 core 321.9 s, 2 cores 230.6 s (1.40×);
  the 4-core configuration did **not** complete (executors lost under memory pressure) and has no
  measurement.

**Tests:** on the development machine with the corpus and all local artifacts, `pytest tests/` →
193 passed, 3 skipped (Airflow-SDK tests; the DAG itself was executed with `airflow dags test`). On a
fresh clone without the dataset or local models: 152 passed, 44 skipped, 0 failed — tests that need
the downloaded corpus, the frozen split file or locally built models skip with the reason stated.

Figures: `reports/phase2/figures/` (each states phase, workload, cohort and configuration). Evidence
index: [`docs/FINAL_REPORT_EVIDENCE.md`](docs/FINAL_REPORT_EVIDENCE.md).

## Installation and demo

**Requirements:** Python ≥ 3.10 (3.11 used), JDK 17+, Docker Desktop (the Docker VM had 6.2 GB),
and a PhysioNet account to download the dataset. The repository contains **no patient records and no
trained model weights**: the dataset, patient-level splits, all models and the MLflow database are
rebuilt locally. What each model directory needs is listed in
[`artifacts/models/README.md`](artifacts/models/README.md).

```bash
pip install -r requirements.txt lightgbm catboost

# 1. Dataset (accept PhysioNet terms first), integrity check, frozen hold-out
pwsh scripts/download_physionet_data.ps1
python scripts/validate_physionet_dataset.py
python scripts/create_frozen_holdout.py --verify

# 2. Images and cluster
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml --profile mlops build
docker compose -f docker/compose.yaml --profile streaming --profile mlops up -d \
  namenode datanode-1 datanode-2 spark-master spark-worker-1 spark-worker-2 kafka mlflow
# Bronze/Silver/Gold on HDFS: see docs/DEMO_BIGDATA.md (section 0)

# 3. Phase 1 reference model (trains on the development side, evaluates the hold-out once)
python scripts/run_reference_baseline.py

# 4. Phase 2 preparation (once): split, Gold features_p2 + snapshots (~13 min), six models (~8 min)
python -c "from src.phase2.splits import build_and_write; build_and_write()"
docker compose -f docker/compose.yaml --profile jobs run --rm spark-client python scripts/phase2/build_gold_p2.py
python scripts/phase2/train_models.py --snapshot cycle0 --cycle cycle0

# 5. Optional: Sepsyd v1 model for the per-patient pages (third-party weights, obtained separately)
bash scripts/convert_legacy_sepsyd_model.sh && python scripts/bootstrap_artifacts.py
```

These steps were run on the development machine; a complete rebuild from a fresh clone on another
machine has not been tested, and retrained models are not guaranteed to reproduce the reported metrics
digit for digit.

Live demo (streaming job → wait for `READY` → replay producer → dashboard → delayed labels → Airflow →
rollback): follow [`docs/FINAL_DEMO_GUIDE.md`](docs/FINAL_DEMO_GUIDE.md), which lists every command and
the expected output of the verified run. Web UIs: Spark `:8080`, HDFS `:9870`, MLflow `:5000`,
Streamlit `:8501`.

Stop without losing data: `docker compose -f docker/compose.yaml --profile streaming --profile mlops
--profile jobs down` (never `down -v`).

## Limitations

Full list: [`docs/FINAL_LIMITATIONS.md`](docs/FINAL_LIMITATIONS.md). Main points:

- One physical machine; the "cluster" is containers on that machine. It demonstrates distribution
  (tasks on two executors, blocks on two DataNodes), not multi-machine speed-up.
- Model training is single-node on a 5,000-patient subset with one fixed configuration per algorithm;
  the Phase 2 champion is weaker than the earlier reference model on the hold-out.
- Streaming is a replay with a simulated clock; labels are released once per episode.
- Airflow was run with `airflow dags test`, not under its scheduler. Streaming picks up a new champion
  only on restart (no hot swap).
- Memory was the main constraint (often < 2 GiB free); the 4-core resource benchmark did not complete.
- Reproduction on a clean machine has not been tested; retraining on another machine is not guaranteed
  to reproduce the metrics digit for digit.
- Out of scope by decision: lakehouse formats, Prometheus/Grafana, drift detection, advanced CI/CD,
  distributed training.

## Attribution and contributions

**Original project.** The idea for this project is taken from, and this work starts from, the team repository
[AIVIETNAM-AIO-PhamTien/Early-Sepsis-Prediction-from-ICU-Clinical-Data](https://github.com/AIVIETNAM-AIO-PhamTien/Early-Sepsis-Prediction-from-ICU-Clinical-Data).
Its full commit history and authorship are preserved here, with one change: patient records, notebook
outputs, third-party model weights, conference PDFs and patient screenshots were removed from every
commit (so commit IDs differ from the team repository; see
[`docs/PUBLICATION_AUDIT.md`](docs/PUBLICATION_AUDIT.md)). Its contributors built the original Streamlit
prediction app, the conversion of the Sepsyd challenge model to portable XGBoost JSON, the LLM
narrative feature, exploratory notebooks and an earlier Airflow retraining prototype.

**Contributions in this repository** (commits from `d932a55` "fix: stabilize sepsis baseline…" onward, author `HiTranh2504`; the team history ends at merge `2aeaff3`):

- Baseline stabilization, official dataset acquisition and validation, frozen hold-out and reference
  baseline.
- Phase 1 Big Data system: HDFS + Spark standalone cluster in Docker, PySpark Bronze/Silver/Gold
  pipeline with proven parity, Kafka + Structured Streaming scorer with per-patient state, benchmarks.
- Phase 2 MLOps: leakage-safe split, HDFS-Gold training snapshots, six-algorithm training with MLflow
  tracking and registry, model-agnostic serving contract, delayed-label replay and ledger, Airflow
  retraining with champion–challenger promotion and rollback, dashboard pages, evidence and reports.

The Sepsyd challenge entry and the PhysioNet 2019 challenge are credited in [`NOTICE`](NOTICE).

## Data, third-party material and licensing

- **Dataset:** PhysioNet/Computing in Cardiology Challenge 2019, DOI
  [10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857). Download it from PhysioNet under its terms;
  required citations are in [`NOTICE`](NOTICE).
- **Third-party code and artifacts** (PhysioNet example code under BSD-2-Clause, conference papers, the
  Sepsyd team's trained model weights) are listed in [`NOTICE`](NOTICE) together with their open
  redistribution questions.
- **License:** no license has been granted for this repository's own code. It remains under default
  copyright of its contributors; no reuse rights are implied. A license can only be chosen with the
  agreement of all contributors.
