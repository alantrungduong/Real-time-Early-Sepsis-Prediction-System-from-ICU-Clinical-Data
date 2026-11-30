# Data Provenance — PhysioNet/CinC Challenge 2019

Where the ICU data in this project comes from, how it was obtained, and what it
contains. Every figure below was measured from the local corpus by
`scripts/validate_physionet_dataset.py`, not copied from documentation.

---

## 1. Dataset

| | |
|---|---|
| **Official name** | Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019 |
| **Version** | **1.0.0** (the only published version) |
| **Authoritative source** | https://physionet.org/content/challenge-2019/1.0.0/ |
| **File root** | https://physionet.org/files/challenge-2019/1.0.0/training/ |
| **DOI** | https://doi.org/10.13026/v64v-d857 |
| **Access** | **Open Access** — no PhysioNet account, credentialing or terms acceptance required |
| **License** | ODC Open Database License (ODbL) v1.0 — `LICENSE.txt` at the dataset root |
| **Published** | 2019-08-05 (source files dated 2019-03-27) |
| **Downloaded** | **2026-09-30** |

### Acquisition method

`scripts/download_physionet_data.ps1`, fetching directly from PhysioNet over
HTTPS. **The Kaggle mirror was not used.** `scripts/download_kaggle_data.ps1`
remains in the repository as an alternative but is not the provenance of this
corpus.

Two source characteristics shaped the script:

1. **No bulk archive exists.** PhysioNet's `/content/challenge-2019/get-zip/1.0.0/`
   endpoint returns **404**, and there is no `training_setA.zip`. Each patient
   file is fetched individually — 40,336 HTTPS requests.
2. **The file list is read from the official directory index**, not assumed from
   a numeric range. Patient ids are not contiguous (Set A spans `p000001`–`p020643`
   for 20,336 patients), so a range-based download would silently miss or
   invent files.

The first full run took ~43 minutes at 16-way parallelism and left **12 files
missing** due to transient `Unable to connect to the remote server` errors. The
script reported them and exited non-zero; re-running fetched exactly those 12
(it skips files already present). Both runs are recorded in this document
because "it eventually succeeded" is not the same as "it succeeded".

> `SHA256SUMS.txt` at the dataset root covers only 3 top-level files
> (`LICENSE.txt` and two SVG diagrams). **It does not checksum the patient
> files**, so per-file verification against the publisher is not possible. The
> integrity evidence available is the file count, the schema check, and the
> temporal-integrity check below.

---

## 2. Local directory structure

```
data/raw/
├── README.md                  (tracked)
├── training_setA/             20,336 .psv   — hospital system A
│   ├── p000001.psv            (tracked demo file)
│   ├── p000003.psv            (tracked demo file)
│   └── ...                    (20,333 ignored)
└── training_setB/             20,000 .psv   — hospital system B
    ├── p100001.psv            (tracked demo file)
    └── ...                    (19,999 ignored)
```

One `.psv` per patient, pipe-delimited, one row per ICU hour. `patient_id` is
**not a column** — it is the filename stem, validated against `^p\d{6}$`.

Regenerate the corpus on a new machine:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_physionet_data.ps1
python scripts/validate_physionet_dataset.py
```

---

## 3. Corpus statistics

Measured 2026-09-30 from `reports/dataset_validation.json`.

### Files and patients

| | Set A | Set B | Total |
|---|---:|---:|---:|
| Patient files | 20,336 | 20,000 | **40,336** |
| Expected (official index) | 20,336 | 20,000 | **40,336** |
| Unique patient ids | — | — | **40,336** |
| Duplicate patient ids | — | — | **0** |
| Malformed filenames | — | — | **0** |

### Rows and labels

| | Set A | Set B | Total |
|---|---:|---:|---:|
| Patient-hour rows | 790,215 | 761,995 | **1,552,210** |
| Positive rows (`SepsisLabel = 1`) | 17,136 | 10,780 | **27,916** |
| Negative rows | — | — | **1,524,294** |
| Positive row rate | — | — | **1.7985 %** |

### Patient-level sepsis

| | Set A | Set B | Total |
|---|---:|---:|---:|
| Patients with ≥1 positive hour | 1,790 | 1,142 | **2,932** |
| Patients with no positive hour | — | — | **37,404** |
| Patient-level prevalence | 8.80 % | 5.71 % | **7.27 %** |

> Set A has a noticeably higher sepsis prevalence than Set B (8.80 % vs 5.71 %).
> The two sets come from different hospital systems, so this is a genuine
> cohort difference, not a data defect. The current pipeline collapses both into
> one cohort — `classify_source` in `silver_pipeline.py` returns the constant
> `"all"` — so per-hospital evaluation is not currently possible.

### ICU stay length (hours per patient)

| min | median | mean | p95 | max |
|---:|---:|---:|---:|---:|
| 8 | 38.0 | 38.48 | 58.0 | **336** |

The 42× spread between median and max matters downstream: the `sepsyd`
inference pipeline is O(T²) in stay length, so the longest stay costs ~1,764×
the work of the median one.

### Storage

| | |
|---|---:|
| Total size on disk | **243.24 MiB** (255,057,613 bytes) |
| Mean file size | 6,323 bytes |
| Files | 40,336 |

---

## 4. Schema

All 40,336 files carry the same 41 columns, in the same order, verified
file-by-file:

```
HR O2Sat Temp SBP MAP DBP Resp EtCO2                             (8 vitals)
BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium
Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium
Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC
Fibrinogen Platelets                                             (26 labs)
Age Gender Unit1 Unit2 HospAdmTime ICULOS                        (6 demographic/admin)
SepsisLabel                                                      (1 label)
```

| Check | Result |
|---|---|
| Files matching the expected schema exactly | **40,336 / 40,336** |
| Missing required columns | **0 files** |
| Unexpected columns | **0 files** |
| Invalid `SepsisLabel` values (outside `{0, 1}`) | **0 files** |

`SepsisLabel` is used verbatim. It is already shifted by the publisher so it
turns 1 **six hours before** clinical onset `t_sepsis`; this repository never
constructs or re-shifts it.

---

## 5. Temporal integrity

| Check | Result |
|---|---|
| `ICULOS` present in every file | **yes** |
| Duplicate `(patient_id, ICULOS)` | **0** |
| Non-monotonic `ICULOS` within a patient | **0** |
| Null / non-numeric `ICULOS` | **0** |
| **Files with any validation error** | **0 / 40,336** |

The corpus satisfies the canonical row-key contract
(`(patient_id, ICULOS)` unique and strictly increasing per patient) defined in
[`BIGDATA_MIGRATION_CONTRACT.md`](BIGDATA_MIGRATION_CONTRACT.md) §C1–C2 —
without any cleaning.

`ICULOS` is a **logical ICU-hour sequence, not a wall-clock timestamp**. No
timestamp column exists anywhere in the dataset (contract §C12).

---

## 6. Checksum strategy

No per-file publisher checksums exist (§1), so integrity rests on:

1. **File count** against the official directory index — 40,336 / 40,336.
2. **Per-file schema and temporal validation** — 0 errors across all files.
3. **A local corpus digest**, recomputable for drift detection:

```
sha256 over sorted (relative_path, sha256(file_bytes)) pairs

  files        : 40,336
  total bytes  : 255,057,613
  corpus digest: sha256:a6e26ad9322667fa71c4cfaee7ad5cbd80120a09909a2c680b2c3ea63044bcbc
```

> **This digest is machine-specific.** See §7 — the three committed demo files
> have CRLF line endings on this checkout, while freshly downloaded files have
> LF. A clean machine with `core.autocrlf=false` would produce a different
> digest. Compare digests only between checkouts with the same line-ending
> configuration.

---

## 7. Official raw data vs the three committed demo files

> **Standalone repository update (2026-11-30):** the three demo patients described in this section,
> their copies in `app/sample_data/` and `tests/fixtures/sample_patient.psv` have been **removed from
> this repository and from its entire Git history**. Download the corpus to obtain them;
> the test fixture is now synthetic (`tests/fixtures/make_synthetic_patient.py`). See
> `docs/PUBLICATION_AUDIT.md`. The text below describes the original team repository.

`data/raw/**` is **local research/coursework data, intentionally excluded from
Git**, with exactly four tracked exceptions:

| Tracked path | Role |
|---|---|
| `data/raw/README.md` | Directory instructions |
| `data/raw/training_setA/p000001.psv` | Demo patient (54 h, non-septic) |
| `data/raw/training_setA/p000003.psv` | Demo patient (48 h, non-septic) |
| `data/raw/training_setB/p100001.psv` | Demo patient (24 h, non-septic) |

They exist so the Streamlit app, the CLI and the test suite work on a fresh
clone with no download. **All three are non-septic**, so they cannot produce
meaningful AUROC / AUPRC / utility figures — see `app/sample_data/README.md`.

### A byte-level difference worth knowing

The download script **skips files that already exist**, so these three were
preserved rather than overwritten. They therefore differ from the other 40,333:

| | Line endings | Source |
|---|---|---|
| 3 committed demo files | **CRLF** | Git checkout with `core.autocrlf=true` |
| 40,333 downloaded files | **LF** | Pristine official bytes |

Verified: a 400-file random sample of the corpus is 100 % LF; the three demo
files are 100 % CRLF. **The content is identical** — the difference is purely
the line terminator introduced by Git on Windows, and `pandas.read_csv` handles
both transparently (all three pass validation with zero errors).

To hold byte-identical official copies, delete the three files and re-run the
download script — but that leaves them modified in `git status`, so it is not
the default.

> Copies of the same three patients also live in `app/sample_data/` (for the UI)
> and `tests/fixtures/sample_patient.psv` (a copy of `p000001`). Those are
> tracked and intentionally duplicated.

---

## 8. Git exclusion

`.gitignore` ignores `data/raw/**/*` and, defensively, every `*.psv`, `*.csv`,
`*.parquet`, `*.zip` and `*.gz` anywhere under `data/`, re-including only the
allow-listed demo files (the allow-list is kept last so the broad rules cannot
override it).

Verified after the download:

```
$ git ls-files data/raw
data/raw/README.md
data/raw/training_setA/p000001.psv
data/raw/training_setA/p000003.psv
data/raw/training_setB/p100001.psv

$ git check-ignore data/raw/training_setA/p010000.psv   ->  IGNORED
$ git status --short data/raw                           ->  (empty; demo files unmodified)
$ git add -An | grep -c 'data/raw/.*\.psv'              ->  0
```

The 40,333 downloaded patient files cannot be staged.

`reports/*.json` is ignored too — `reports/dataset_validation.json` is
regenerated by the validation script rather than committed.

---

## 9. Citation

When using this dataset, cite both the Challenge article and PhysioNet, as
required by the source page:

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B.,
> Nemati, S., Clifford, G. D., & Sharma, A. (2019). Early Prediction of Sepsis
> from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.
> *Critical Care Medicine*, 48(2), 210–217.

> Reyna, M., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Westover, M. B.,
> Sharma, A., Nemati, S., & Clifford, G. (2019). Early Prediction of Sepsis from
> Clinical Data: the PhysioNet/Computing in Cardiology Challenge 2019
> (version 1.0.0). PhysioNet. https://doi.org/10.13026/v64v-d857

> Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R.,
> Mietus, J. E., Moody, G. B., Peng, C. K., & Stanley, H. E. (2000). PhysioBank,
> PhysioToolkit, and PhysioNet: Components of a new research resource for
> complex physiologic signals. *Circulation*, 101(23), e215–e220.

Data use is governed by the **ODC Open Database License (ODbL) v1.0**
(`LICENSE.txt` at the dataset root), which requires attribution and share-alike
for derived databases.

---

## 10. What this corpus unblocks

The repository previously held 3 patients, 126 rows and **zero positive labels**,
which made every positive-class metric undefined. With the full corpus present:

| Previously blocked | Now possible |
|---|---|
| Real AUROC / AUPRC / utility | 27,916 positive rows across 2,932 septic patients |
| Meaningful performance gate | A champion can now have real metrics to defend |
| Frozen versioned hold-out set (contract §C4) | 40,336 patients available to split |
| Scalability benchmark baseline | 1.55 M rows, 243 MiB — the reference point Phase 1 needs |

Still outstanding, and deliberately **not** done in this phase: no training was
run, no Silver/Gold was generated, no model artifact changed, and
`artifacts/current_model.json` still points at `v1` / `sepsyd`.
