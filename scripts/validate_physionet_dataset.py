"""Validate a local PhysioNet/CinC Challenge 2019 raw corpus.

Reads every patient ``.psv`` under the raw data root and writes a
machine-readable report to ``reports/dataset_validation.json``.

This script is **strictly read-only**: it never imputes, normalizes, rewrites,
converts or reorders anything. The raw layer is immutable — Silver and Gold are
produced by the pipeline, not by this script.

    python scripts/validate_physionet_dataset.py
    python scripts/validate_physionet_dataset.py --raw-dir data/raw --strict

Exit codes: 0 = validation completed (``--strict`` also requires zero errors),
1 = validation found errors under ``--strict``, 2 = could not run at all.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: The 41 columns every official Challenge 2019 training file carries.
EXPECTED_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS", "SepsisLabel",
]

PATIENT_ID_PATTERN = re.compile(r"^p\d{6}$")
EXPECTED_SET_COUNTS = {"training_setA": 20336, "training_setB": 20000}

#: Patient files committed to the repository as demo data, kept distinct from
#: the downloaded corpus in the report.
DEMO_FILES = {
    "training_setA/p000001.psv",
    "training_setA/p000003.psv",
    "training_setB/p100001.psv",
}


class PatientStats:
    __slots__ = (
        "patient_id", "relative_path", "n_rows", "n_positive", "size_bytes",
        "errors", "iculos_min", "iculos_max",
    )

    def __init__(self, patient_id: str, relative_path: str) -> None:
        self.patient_id = patient_id
        self.relative_path = relative_path
        self.n_rows = 0
        self.n_positive = 0
        self.size_bytes = 0
        self.errors: list[str] = []
        self.iculos_min: float | None = None
        self.iculos_max: float | None = None


def _parse_patient_file(path: Path, root: Path) -> PatientStats:
    """Parse one .psv without pandas — 40k small files make per-call cost matter."""
    relative = path.relative_to(root).as_posix()
    stats = PatientStats(path.stem, relative)
    stats.size_bytes = path.stat().st_size

    if not PATIENT_ID_PATTERN.fullmatch(path.stem):
        stats.errors.append(f"malformed patient filename: {path.name}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline().strip()
        if not header_line:
            stats.errors.append("empty file (no header)")
            return stats

        columns = header_line.split("|")
        if columns != EXPECTED_COLUMNS:
            missing = [c for c in EXPECTED_COLUMNS if c not in columns]
            unexpected = [c for c in columns if c not in EXPECTED_COLUMNS]
            if missing:
                stats.errors.append(f"missing columns: {missing[:5]}")
            if unexpected:
                stats.errors.append(f"unexpected columns: {unexpected[:5]}")
            if not missing and not unexpected:
                stats.errors.append("column order differs from the official schema")

        try:
            iculos_index = columns.index("ICULOS")
            label_index = columns.index("SepsisLabel")
        except ValueError:
            stats.errors.append("ICULOS or SepsisLabel column is absent")
            return stats

        seen_iculos: set[float] = set()
        previous: float | None = None
        bad_labels: set[str] = set()

        for line in handle:
            line = line.rstrip("\r\n")
            if not line:
                continue
            fields = line.split("|")
            if len(fields) != len(columns):
                stats.errors.append(
                    f"row {stats.n_rows + 1} has {len(fields)} fields, expected {len(columns)}"
                )
                continue
            stats.n_rows += 1

            raw_label = fields[label_index].strip()
            if raw_label in ("1", "1.0"):
                stats.n_positive += 1
            elif raw_label not in ("0", "0.0"):
                bad_labels.add(raw_label)

            raw_iculos = fields[iculos_index].strip()
            if raw_iculos in ("", "NaN", "nan", "NA"):
                stats.errors.append("ICULOS is null on at least one row")
                continue
            try:
                value = float(raw_iculos)
            except ValueError:
                stats.errors.append(f"ICULOS is not numeric: {raw_iculos!r}")
                continue

            if value in seen_iculos:
                stats.errors.append(f"duplicate (patient_id, ICULOS) at ICULOS={value:g}")
            seen_iculos.add(value)
            if previous is not None and value <= previous:
                stats.errors.append(f"non-monotonic ICULOS at {value:g} (previous {previous:g})")
            previous = value

            if stats.iculos_min is None or value < stats.iculos_min:
                stats.iculos_min = value
            if stats.iculos_max is None or value > stats.iculos_max:
                stats.iculos_max = value

        if bad_labels:
            stats.errors.append(f"invalid SepsisLabel values: {sorted(bad_labels)[:5]}")
        if stats.n_rows == 0:
            stats.errors.append("file has a header but no data rows")

    return stats


def _percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return float(ordered[index])


def validate(raw_dir: Path) -> dict[str, Any]:
    if not raw_dir.is_dir():
        raise SystemExit(f"Raw data directory not found: {raw_dir}")

    paths = sorted(raw_dir.rglob("*.psv"))
    if not paths:
        raise SystemExit(f"No .psv files found under {raw_dir}")

    per_set: Counter[str] = Counter()
    all_stats: list[PatientStats] = []
    for path in paths:
        stats = _parse_patient_file(path, raw_dir)
        all_stats.append(stats)
        per_set[path.parent.relative_to(raw_dir).as_posix() or "."] += 1

    id_counts = Counter(s.patient_id for s in all_stats)
    duplicate_ids = sorted(pid for pid, count in id_counts.items() if count > 1)
    malformed = sorted(s.relative_path for s in all_stats if not PATIENT_ID_PATTERN.fullmatch(s.patient_id))

    lengths = [s.n_rows for s in all_stats if s.n_rows > 0]
    total_rows = sum(s.n_rows for s in all_stats)
    total_positive = sum(s.n_positive for s in all_stats)
    septic = [s for s in all_stats if s.n_positive > 0]
    total_bytes = sum(s.size_bytes for s in all_stats)

    rows_by_set: Counter[str] = Counter()
    positives_by_set: Counter[str] = Counter()
    septic_by_set: Counter[str] = Counter()
    for stats in all_stats:
        group = stats.relative_path.rsplit("/", 1)[0] if "/" in stats.relative_path else "."
        rows_by_set[group] += stats.n_rows
        positives_by_set[group] += stats.n_positive
        if stats.n_positive > 0:
            septic_by_set[group] += 1

    errors = [
        {"file": s.relative_path, "errors": s.errors[:5]}
        for s in all_stats
        if s.errors
    ]

    schema_ok = not any("column" in e.lower() for entry in errors for e in entry["errors"])
    temporal_errors = [
        entry for entry in errors
        if any(
            key in e
            for e in entry["errors"]
            for key in ("ICULOS", "duplicate (patient_id", "non-monotonic")
        )
    ]
    label_errors = [
        entry for entry in errors
        if any("SepsisLabel" in e for e in entry["errors"])
    ]

    completeness = {
        name: {
            "expected": expected,
            "actual": per_set.get(name, 0),
            "complete": per_set.get(name, 0) == expected,
        }
        for name, expected in EXPECTED_SET_COUNTS.items()
    }
    is_full_corpus = all(entry["complete"] for entry in completeness.values())

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "source": {
            "name": "PhysioNet/Computing in Cardiology Challenge 2019 — Early Prediction of Sepsis from Clinical Data",
            "version": "1.0.0",
            "url": "https://physionet.org/content/challenge-2019/1.0.0/",
            "license": "ODC Open Database License (ODbL) v1.0",
        },
        "A_file_counts": {
            "by_directory": dict(sorted(per_set.items())),
            "total_patient_files": len(all_stats),
            "expected_total": sum(EXPECTED_SET_COUNTS.values()),
            "completeness": completeness,
            "is_full_corpus": is_full_corpus,
        },
        "B_patient_counts": {
            "unique_patient_ids": len(id_counts),
            "duplicate_patient_ids": duplicate_ids[:20],
            "n_duplicate_patient_ids": len(duplicate_ids),
            "malformed_filenames": malformed[:20],
            "n_malformed_filenames": len(malformed),
        },
        "C_row_counts": {
            "total_patient_hours": total_rows,
            "by_directory": dict(sorted(rows_by_set.items())),
        },
        "D_label_distribution": {
            "positive_rows": total_positive,
            "negative_rows": total_rows - total_positive,
            "positive_pct": round(100.0 * total_positive / total_rows, 4) if total_rows else 0.0,
            "positive_rows_by_directory": dict(sorted(positives_by_set.items())),
            "invalid_label_files": len(label_errors),
        },
        "E_patient_level_sepsis": {
            "septic_patients": len(septic),
            "non_septic_patients": len(all_stats) - len(septic),
            "patient_prevalence_pct": round(100.0 * len(septic) / len(all_stats), 4) if all_stats else 0.0,
            "septic_patients_by_directory": dict(sorted(septic_by_set.items())),
        },
        "F_stay_length_hours": {
            "min": min(lengths) if lengths else 0,
            "median": float(statistics.median(lengths)) if lengths else 0.0,
            "mean": round(statistics.fmean(lengths), 4) if lengths else 0.0,
            "p95": _percentile(lengths, 0.95),
            "max": max(lengths) if lengths else 0,
        },
        "G_schema": {
            "expected_columns": EXPECTED_COLUMNS,
            "n_expected_columns": len(EXPECTED_COLUMNS),
            "all_files_match_expected_schema": schema_ok,
            "files_with_schema_errors": len(errors) - len(temporal_errors) - len(label_errors),
        },
        "H_temporal_integrity": {
            "files_with_temporal_errors": len(temporal_errors),
            "examples": temporal_errors[:10],
            "iculos_present_in_all_files": all(
                s.iculos_min is not None for s in all_stats if s.n_rows > 0
            ),
        },
        "I_storage": {
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / (1024 * 1024), 2),
            "mean_file_bytes": round(total_bytes / len(all_stats), 1) if all_stats else 0.0,
        },
        "demo_files": {
            "committed_to_git": sorted(DEMO_FILES),
            "note": "Committed demo files; the rest of data/raw is git-ignored local research data.",
        },
        "errors": {
            "n_files_with_errors": len(errors),
            "examples": errors[:20],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw-dir",
        default=str(PROJECT_ROOT / "data" / "raw"),
        help="Root holding training_setA/ and training_setB/ (default: data/raw)",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "reports" / "dataset_validation.json"),
        help="Where to write the JSON report (default: reports/dataset_validation.json)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when any file has a validation error",
    )
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir).resolve()
    print(f"Validating raw corpus at {raw_dir} (read-only) ...")
    report = validate(raw_dir)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")

    files = report["A_file_counts"]
    rows = report["C_row_counts"]
    labels = report["D_label_distribution"]
    patients = report["E_patient_level_sepsis"]
    lengths = report["F_stay_length_hours"]
    storage = report["I_storage"]

    print()
    print(f"  patient files     : {files['total_patient_files']:,} / {files['expected_total']:,} expected")
    for name, entry in files["completeness"].items():
        mark = "OK " if entry["complete"] else "!! "
        print(f"    {mark}{name:<16}: {entry['actual']:,} / {entry['expected']:,}")
    print(f"  unique patients   : {report['B_patient_counts']['unique_patient_ids']:,}")
    print(f"  patient-hours     : {rows['total_patient_hours']:,}")
    print(f"  positive rows     : {labels['positive_rows']:,} ({labels['positive_pct']}%)")
    print(f"  negative rows     : {labels['negative_rows']:,}")
    print(f"  septic patients   : {patients['septic_patients']:,} ({patients['patient_prevalence_pct']}%)")
    print(f"  stay length (h)   : min={lengths['min']} median={lengths['median']} "
          f"mean={lengths['mean']} p95={lengths['p95']} max={lengths['max']}")
    print(f"  schema consistent : {report['G_schema']['all_files_match_expected_schema']}")
    print(f"  temporal errors   : {report['H_temporal_integrity']['files_with_temporal_errors']:,} file(s)")
    print(f"  disk size         : {storage['total_mib']:,} MiB "
          f"(mean {storage['mean_file_bytes']:,} B/file)")
    print(f"  full corpus       : {files['is_full_corpus']}")
    print()
    print(f"Report written to {output}")

    n_errors = report["errors"]["n_files_with_errors"]
    if n_errors:
        print(f"WARNING: {n_errors} file(s) have validation errors.", file=sys.stderr)
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
