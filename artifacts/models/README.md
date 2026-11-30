# Model artifacts — local preparation

No trained model weights are committed. Every model directory below is rebuilt
locally and is git-ignored. Only `v1/preprocessor.json` (per-variable means and
standard deviations, no patient rows) and `../splits/holdout_v1.json` (split
seed, strategy and SHA-256 digest) are tracked.

| Directory | Used by | How to build |
|---|---|---|
| `v1/` (Sepsyd challenge model) | *Patient prediction* and *Unit watchlist* pages | Steps 1–3 below |
| `reference_baseline_v1/` | Phase 1 batch/streaming reference, Phase 2 Gold build | `python scripts/run_reference_baseline.py` (trains on the development side of `holdout_v1`, evaluates the hold-out once; see `docs/REFERENCE_BASELINE_V1.md`) |
| `../phase2/` (bundles, preprocessor `p2_preproc_v1`) | Phase 2 training, MLflow registry, streaming champion | `docs/FINAL_DEMO_GUIDE.md`, section 0 |

## Sepsyd v1 (third-party weights)

The Sepsyd team's trained model belongs to its authors, who published inference
code but no licence for the weights, so this repository does not redistribute
them (see `NOTICE`).

1. Obtain the Sepsyd entry's model file `f120d4e02n8010val434.pickle.dat` from the
   official PhysioNet/CinC 2019 challenge entries
   (`physionetchallenges/2019ChallengeEntries`), under its authors' terms, and place
   it in `vendor/sepsyd_original/`.
2. Convert it to portable XGBoost JSON (Docker; uses XGBoost 0.90 then 1.7.6):
   `bash scripts/convert_legacy_sepsyd_model.sh` → `artifacts/models/v1/model.json`.
3. Write the preprocessor, feature config and `artifacts/current_model.json`:
   `python scripts/bootstrap_artifacts.py`.

Without these steps the Big Data pipeline and Phase 2 MLOps are unaffected and every
dashboard page still loads (verified with Streamlit AppTest on a clean clone: six
pages, no exception); the sidebar shows "Model file not found" for the Sepsyd model,
the per-patient pages cannot score, and
`tests/test_prediction.py::test_e2e_prediction` is skipped.

## Retraining DAG output (legacy `team_v1` pipeline)

After a successful run of the legacy `sepsis_retraining` DAG, a version directory
such as `model_v1/` contains `model.json`, `preprocessor.json`,
`feature_config.json`, `feature_schema.json`, `threshold.json`, `metrics.json`,
`cv_results.json`, `utility_config.json` and `metadata.json`, and
`artifacts/current_model.json` is rewritten to point at it.
