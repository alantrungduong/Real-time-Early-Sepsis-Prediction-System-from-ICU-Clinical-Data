# Publication audit — standalone repository

Audit of the history intended for the standalone repository `Real-Time-Sepsis-BigData-MLOps`
(source: branch `phase2-bigdata-mlops`, baseline commit `4c131ea`, 70 commits, 339 distinct paths
ever committed). Performed 2026-11-30, read-only, before any push.

**Status: BLOCKED — nothing has been pushed.** The repository owner chose to wait for redistribution
rights to be confirmed before creating or pushing the repository.

## 1. Credentials and secrets — no finding

Searched every blob of all 70 commits for Google/OpenAI/GitHub/AWS/Slack token formats and private-key
headers: **no match**. Only placeholders exist (`GEMINI_API_KEY = "your-key"` in documentation,
`.streamlit/secrets.toml.example`). `docker/hadoop.env` contains Hadoop configuration only. The MLflow
database, model checkpoints, Phase 2 data, splits and predictions are git-ignored and were never
committed.

## 2. Items that block publication with full history

| Item | Where | At tip | In history | Issue |
|---|---|:---:|:---:|---|
| 3 de-identified PhysioNet patient records (7 `.psv` files) | `data/raw/training_set{A,B}/`, `app/sample_data/`, `tests/fixtures/sample_patient.psv` | yes | yes | Raw patient data. The dataset licence permits redistribution with attribution, but the owner's instruction excludes raw patient data from the new repository. Used by the demo app and some tests. |
| Small patient-row excerpts in notebook outputs | `notebooks/` (and earlier paths `data/`, `reproduce/`) | yes | yes | 1–8 patient ids per notebook in printed DataFrames. |
| Sepsyd original trained model (pickle) | `original/f120d4e02n8010val434.pickle.dat` | no | yes | Third-party model weights; the authors stated no licence for the weights. |
| Converted Sepsyd model | `artifacts/models/v1/model.json` (tip), `artifacts/models/v1/model.pkl` (history) | yes | yes | Format conversion of the same weights; same rights question. Used by the patient-prediction page. |
| Conference papers (PDF) | `vendor/sepsyd_original/Sepsyd_original_paper.pdf`, `notebooks/reproduction/PublishedPaperCinC2019-423.pdf` (earlier `original/`, `reproduce/`) | yes | yes | No identified grant to redistribute the papers; cite by DOI/URL instead. |
| Project code without a licence | whole repository | — | — | Default copyright held jointly by the contributors: 5 distinct e-mail addresses (7 author names) in the original team history up to `d55a610`, plus `HiTranh2504` for `773b8e9`…`4c131ea`; neither the team repository nor the fork declares a licence (GitHub API: `license: null`). A private copy for the course is the owner's decision; public redistribution or a licence requires all contributors' agreement. |

Preserving the history unchanged necessarily uploads every item above, even if they are removed at
the tip. Excluding them requires a filtered copy of the history (all commit SHAs change) and makes the
patient-prediction page and some tests depend on locally rebuilt artifacts
(`scripts/bootstrap_artifacts.py`, PhysioNet download).

## 3. Other observations

- Commit metadata contains the names and e-mail addresses of the original contributors (already public
  in the team repository).
- Licensed third-party code: `vendor/sepsyd_original/` — PhysioNet example template, BSD-2-Clause
  (`LICENSE.txt` included).

## 4. Decisions required before pushing

1. Rights: written confirmation from the original contributors (code) and a decision on the Sepsyd
   weights and the two PDFs.
2. History: keep it unchanged (private only) or publish a filtered history without the items in §2.
3. Authentication: `gh` must be logged in as `alantrungduong` (the current `gh` account cannot create
   repositories for that user).
4. Visibility: private first; public only after rights are confirmed and the owner approves.

## 5. Prepared metadata (not yet applied)

- Description: *Real-time sepsis early-warning prototype on ICU data: HDFS data lake, Spark batch &
  Structured Streaming, Kafka, six-model comparison with MLflow, Airflow retraining with
  champion–challenger promotion. Research prototype, not for clinical use.*
- Topics: `big-data`, `apache-spark`, `spark-streaming`, `pyspark`, `hdfs`, `apache-kafka`, `mlflow`,
  `apache-airflow`, `mlops`, `sepsis`, `icu`, `physionet`, `healthcare-ai`, `xgboost`, `catboost`,
  `lightgbm`, `streamlit`, `docker-compose`, `data-lake`, `medallion-architecture`
