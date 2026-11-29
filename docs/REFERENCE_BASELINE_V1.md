# Reference Baseline v1 — the frozen single-machine measurement

This is the number the Big Data migration gets compared against.

Everything here was produced by one command on one laptop, using pandas and
XGBoost with no distributed infrastructure of any kind. Phase 1 replaces the
processing layer with PySpark. When it does, two separate questions have to be
answered — *did the model stay the same?* and *did it get faster?* — and this
document fixes the numbers that answer both.

Machine-readable source of truth: [`reports/baseline/reference_baseline_v1.json`](../reports/baseline/reference_baseline_v1.json).
Everything below is read out of that file. Where the two disagree, the JSON wins.

---

## 1. How to reproduce it

```bash
python scripts/run_reference_baseline.py --label reference_baseline_v1
```

No other flags were used. In particular `--sepsyd-limit` and `--skip-sepsyd`
were **not** set, so the Sepsyd comparison covers all 8,067 hold-out patients
rather than a sample.

The run writes a cross-validation checkpoint to
`.checkpoints/reference_baseline_v1_cv_result.joblib`. A re-run picks it up
automatically and skips straight to `final_fit`; `--no-resume` forces the full
7-hour recomputation.

---

## 2. The frozen split

Patient-level, stratified, seeded, and hashed. No row of a hold-out patient ever
appears in training.

| | patients | rows | septic patients | septic rate | Set A | Set B |
|---|---|---|---|---|---|---|
| Development | 32,269 | 1,238,427 | 2,346 | 7.270 % | 16,269 | 16,000 |
| Hold-out | 8,067 | 313,783 | 586 | 7.264 % | 4,067 | 4,000 |
| **Total** | **40,336** | **1,552,210** | **2,932** | | 20,336 | 20,000 |

- `split_version`: `holdout_v1`, `seed` 42, `holdout_fraction` 0.2
- Strata: `(source, ever_septic)`
- Assignment digest: `sha256:5d9acaa60d35c59f68fe01d4b1834309a72908b464e531a127ec070109890ff1`

The septic rate matches to the fourth decimal across the two sides, and the
Set A / Set B balance is preserved, which is what the stratification is for.

`load_split()` verifies the digest on every read. **If that digest ever changes,
every number in this document is void.**

---

## 3. The model

| | |
|---|---|
| Pipeline | `team_v1` |
| Type | `xgboost.Booster`, custom weighted log-loss objective, `positive_weight` 40.0 |
| Features | 415 (83 columns × 5 lookback hours) |
| Feature schema | `cleaning_all_features_h5_v1` |
| Lookback / moving window / delta lag | 5 h / 6 h / 1 h |
| Selected params | `max_depth` 3, `eta` 0.1, `tree_method` `hist`, `seed` 42 |
| Boosting rounds | 109 |
| Threshold | 0.45 |
| Registered as | `artifacts/models/reference_baseline_v1` |
| **Promoted** | **No** |

`tree_method` is `hist` **on CPU**. The machine has a GTX 1650 and the installed
XGBoost is CUDA-capable, but switching to `device="cuda"` changes float
accumulation order and the quantile sketch, which would produce different numbers
and defeat the purpose of a frozen reference. The GPU is recorded, not used.

`artifacts/current_model.json` was not touched. It still points at `v1` /
`sepsyd`. Promotion is a separate, gated decision — see
[`src/pipelines/registry/promotion.py`](../src/pipelines/registry/promotion.py).

---

## 4. ML results

### Cross-validation, development only (10 folds)

| | |
|---|---|
| Mean AUPRC | **0.11587 ± 0.00938** |
| Mean Utility | 0.37493 |

Search: 3 candidates × 3 folds, then 10-fold finalization. Candidates were
`{max_depth 4, eta 0.1}`, `{max_depth 3, eta 0.1}`, `{max_depth 4, eta 0.05}`.

### Hold-out, touched exactly once

| cohort | AUROC | AUPRC | Utility |
|---|---|---|---|
| **Full** | 0.8286 | **0.1149** | **0.3926** |
| Set A | 0.8117 | 0.1100 | 0.4065 |
| Set B | 0.8387 | 0.1241 | 0.3703 |

**The cross-validation estimate predicted the hold-out result.** CV said
0.11587 ± 0.00938; the hold-out returned 0.1149 — inside a tenth of a standard
deviation. Utility likewise: 0.3749 predicted, 0.3926 observed. This is the
strongest available evidence that the split is sound, that there is no leakage
between the two sides, and that the model is not overfitted to the development
patients.

Set B scores higher than Set A on AUROC and AUPRC but lower on Utility. The two
sets are different hospital systems with different sampling, so this is expected
rather than alarming; it is the reason the per-source breakdown is reported at
all.

---

## 5. The Sepsyd comparison — read this before quoting it

The run also scored the currently-served `sepsyd` model on the same 8,067
hold-out patients.

| cohort | | AUROC | AUPRC | Utility |
|---|---|---|---|---|
| Full | team_v1 | 0.8286 | 0.1149 | 0.3926 |
| Full | **sepsyd** | **0.8857** | **0.1643** | **0.5122** |
| Set A | sepsyd | 0.8722 | 0.1598 | 0.5227 |
| Set B | sepsyd | 0.8966 | 0.1737 | 0.4953 |

Sepsyd wins on every cohort and every metric. **This does not mean the new model
is worse, and this number must not be used as a bar for Phase 1 to clear.**

What is documented and verified:

- The served `sepsyd` artifact is the Sepsyd team's **own pre-trained competition
  entry**, taken from `physionetchallenges/2019ChallengeEntries` and only
  converted from pickle to XGBoost JSON. The authors published inference code
  only — no training code, no training split
  (`README.md`, [`docs/REPORT.md`](REPORT.md)).
- `holdout_v1` is drawn from `training_setA` + `training_setB`, 40,336 patients,
  which **is** the public Challenge 2019 training corpus.

What follows from that:

- The Sepsyd authors trained on that same public corpus, so some or all of the
  8,067 hold-out patients **may** have been part of their training data. This
  overlap cannot be excluded, but it has not been established either: their
  training split is unpublished. `team_v1` has provably not seen them.

What could **not** be verified:

- The exact patient list the Sepsyd authors trained on. They never published it.
  The overlap is a strong inference from the documented provenance, not a proven
  fact.

So the Sepsyd row is kept for two legitimate uses — as a *systems* measurement
(it is the production inference path, and it costs 1,039 s on this cohort) and as
an honest record of what the previously-served model reports. It is not a valid
ML target.

**The ML invariant for Phase 1 is reproducing `team_v1`'s numbers on this same
frozen hold-out, not beating Sepsyd's.**

---

## 6. Systems results

Environment: AMD Ryzen 5 5500U, 6 physical / 12 logical cores, 23.34 GiB RAM,
Windows 11, Python 3.13.9, pandas 2.3.3, numpy 2.3.5, XGBoost 3.2.0,
scikit-learn 1.7.2. Available RAM at start: 5.34 GiB.

| stage | seconds | share of corrected total | peak RSS |
|---|---:|---:|---:|
| `development_read` | 124.4 | 0.5 % | 2.05 GiB |
| `training_workflow` (CV) | 25,526.6 → **22,941.6** corrected | 89.2 % | 12.35 GiB |
| `final_fit` | 1,385.8 | 5.4 % | 5.42 GiB |
| `holdout_read` | 41.7 | 0.2 % | 0.80 GiB |
| `holdout_evaluation` | 177.3 | 0.7 % | 2.08 GiB |
| `sepsyd_evaluation` | 1,039.4 | 4.0 % | 0.53 GiB |
| **TOTAL** | 28,295.4 → **25,710.4** corrected | | **12.35 GiB** |

Corrected = 7 h 08 m. Reported = 7 h 51 m. The difference is explained below.

**Training is 94.6 % of the run** (`training_workflow` + `final_fit`), and
earlier profiling attributed roughly 87 % of training time to pandas feature
engineering rather than to XGBoost itself. That single fact is the entire
justification for Phase 1: the bottleneck is the feature pipeline, which is
distributable, not the booster. See [`SCALABILITY_PROTOCOL.md`](SCALABILITY_PROTOCOL.md).

### Why the raw timings are an upper bound, not a clean measurement

**Hibernation.** The user hibernated the machine mid-run in order to power it
off, and the process was restored intact. Deliberate preservation — not a crash,
not an OOM, not a methodology change.

- Window: `2026-10-01 08:58:11` → `09:41:16`, **2,585 s**
- `time.perf_counter()` **counted it**, so `training_workflow`'s reported
  25,526.6 s includes 43 minutes during which the machine was switched off.
- How that was established: the CV checkpoint was written at 10:25:55;
  subtracting 25,526.64 s places the stage start at 03:20:29. Independently,
  process start (03:18:27) plus the measured `development_read` (124.37 s) gives
  03:20:31. The two agree to 2 seconds, which is only possible if the hibernated
  interval was counted.
- Full evidence:
  [`reports/benchmarks/reference_baseline_v1_run3_interruption.json`](../reports/benchmarks/reference_baseline_v1_run3_interruption.json).

**Memory pressure.** The run executed with committed memory at 38.35 GiB against
23.34 GiB of physical RAM, available RAM near zero, and continuous paging. Worst
observed swap growth was +5.27 GiB. Timings are inflated by that paging.

What survives both caveats and is still safe to compare:

- the **relative** cost split across stages,
- **peak RSS**, which is what motivates distributing the work at all,
- every row count, feature width, fold count and configuration value.

A PySpark run that merely beats 25,710 s has not yet beaten an unloaded single
machine. Say so explicitly when reporting the speed-up.

---

## 7. What Phase 1 has to reproduce

Full list in [`BIGDATA_MIGRATION_CONTRACT.md`](BIGDATA_MIGRATION_CONTRACT.md)
(invariants C1–C16). The ones this baseline pins numerically:

1. The same `holdout_v1` split, verified by the same SHA-256 digest.
2. The same 415 features from the same schema version.
3. `team_v1` hold-out AUPRC within the gate tolerance of **0.1149** and Utility
   within tolerance of **0.3926** (`DEFAULT_MAX_AUPRC_DROP` 0.005,
   `DEFAULT_MAX_UTILITY_DROP` 0.01).
4. The `(patient_id, ICULOS)` row key, with features and labels derived from the
   same canonical frame rather than from physical row order.
5. The hold-out touched exactly once, after training is complete.

---

## 8. Run history

This baseline took three attempts. The first two produced no ML results.

| attempt | outcome | record |
|---|---|---|
| 1 | **Not a failure.** Recorded at the time as an OOM death at 46.9 min; that was wrong — a monitoring bug matched processes by cmdline, which transiently returned nothing, and the absence was misread as termination. The process was alive and is the same one as attempt 2. The memory pressure in that file was real; the death was not. | [`..._ATTEMPT_FAILED.json`](../reports/benchmarks/reference_baseline_v1_ATTEMPT_FAILED.json) (corrected in place, original wording preserved in `superseded_notice`) |
| 2 | Interrupted deliberately by the user at 91.6 min to shut the machine down. No hold-out contact, no model registered, nothing written. | [`..._ATTEMPT_2_INTERRUPTED.json`](../reports/benchmarks/reference_baseline_v1_ATTEMPT_2_INTERRUPTED.json) |
| 3 | **Completed.** Hibernated mid-run for 43 min and resumed intact. | [`..._run3_interruption.json`](../reports/benchmarks/reference_baseline_v1_run3_interruption.json) + this document |

Across all three, the methodology never changed: same split, same seed, same 3
candidates, same 3-fold search and 10-fold finalization, same 415 features, same
5-hour lookback, and `artifacts/current_model.json` untouched throughout.

---

## 9. Known limitations

- **Timing is an upper bound.** Hibernation and paging, as above. A clean
  measurement would need an idle machine and an uninterrupted run; neither was
  available.
- **The Sepsyd comparison is potentially contaminated** (possible, unverifiable
  training overlap). Section 5.
- **No per-fold checkpointing.** The CV checkpoint is written only after all 19
  fold-fits finish, which is why two interruptions cost everything up to that
  point. Worth fixing before any future long run; not fixed here because fixing
  it would have meant restarting.
- **`AUPRC ≈ 0.115` is low in absolute terms.** That is characteristic of this
  task — a 7.3 % positive rate at the patient level and far lower at the row
  level — and is in line with published Challenge 2019 entries. It is a baseline
  to migrate faithfully, not a clinically deployable model.
- **Single machine, single run.** No repeated trials, so there is no variance
  estimate on any of the timings.
