"""Create (or verify) the frozen development / hold-out patient split.

    python scripts/create_frozen_holdout.py            # create if absent
    python scripts/create_frozen_holdout.py --verify   # rebuild and compare, write nothing
    python scripts/create_frozen_holdout.py --force    # overwrite an existing split

The split is frozen on purpose: re-running must reproduce the identical
partition. ``--verify`` is the check that it still does, and it is safe to run
in CI because it never writes.

Writes ``artifacts/splits/holdout_v1{.json,_patients.csv}`` and a summary to
``reports/frozen_holdout_v1.json``. It never touches the raw corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Work whether invoked as `python scripts/...` or `python -m scripts....`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pipelines.config import load_config, resolve_project_path
from src.pipelines.splits.holdout import (
    DEVELOPMENT,
    HOLDOUT,
    assign_holdout,
    build_patient_manifest,
    load_split,
    summarise_split,
    write_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default=None, help="Raw corpus root (default: config data.raw_dir)")
    parser.add_argument("--verify", action="store_true", help="Rebuild and compare; write nothing")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing frozen split")
    parser.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "reports" / "frozen_holdout_v1.json"),
        help="Where to write the summary report",
    )
    args = parser.parse_args(argv)

    config = load_config()
    holdout_config = config["holdout"]
    split_version = holdout_config["split_version"]
    seed = int(holdout_config["seed"])
    fraction = float(holdout_config["holdout_fraction"])
    strata = list(holdout_config["strata_columns"])
    split_dir = resolve_project_path(holdout_config["manifest_dir"])
    raw_dir = Path(args.raw_dir) if args.raw_dir else resolve_project_path(config["data"]["raw_dir"])

    existing_json = split_dir / f"{split_version}.json"
    if existing_json.is_file() and not (args.force or args.verify):
        print(f"Frozen split already exists: {existing_json}")
        print("Use --verify to check reproducibility, or --force to overwrite.")
        return 0

    print(f"Scanning patient manifest from {raw_dir} ...")
    manifest = build_patient_manifest(raw_dir)
    print(f"  {len(manifest):,} patients, {int(manifest['n_hours'].sum()):,} patient-hours")

    assigned = assign_holdout(manifest, seed=seed, holdout_fraction=fraction, strata_columns=strata)
    summary = summarise_split(assigned)

    if args.verify:
        table, metadata = load_split(split_dir, split_version)
        rebuilt = assigned[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
        stored = table[["patient_id", "split"]].sort_values("patient_id").reset_index(drop=True)
        if rebuilt.equals(stored):
            print(f"VERIFIED: rebuilding {split_version} reproduces the stored split exactly.")
            print(f"  seed={metadata['seed']} fraction={metadata['holdout_fraction']}")
            return 0
        differing = (rebuilt["split"] != stored["split"]).sum()
        print(f"MISMATCH: {differing:,} patient(s) differ from the stored split.", file=sys.stderr)
        return 1

    paths = write_split(
        assigned,
        split_dir,
        split_version=split_version,
        seed=seed,
        holdout_fraction=fraction,
        strata_columns=strata,
        dataset_version="physionet-challenge-2019-v1.0.0",
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "split_version": split_version,
                "seed": seed,
                "holdout_fraction": fraction,
                "strata_columns": strata,
                "manifest_csv": str(paths["csv"]),
                "manifest_json": str(paths["json"]),
                "counts": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    development = summary[DEVELOPMENT]
    holdout = summary[HOLDOUT]
    print()
    print(f"  {'':<14}{'patients':>10}{'rows':>12}{'septic':>9}{'septic %':>10}   sources")
    for name, part in ((DEVELOPMENT, development), (HOLDOUT, holdout)):
        sources = ", ".join(f"{k}={v:,}" for k, v in sorted(part["source_distribution"].items()))
        print(
            f"  {name:<14}{part['n_patients']:>10,}{part['n_rows']:>12,}"
            f"{part['n_septic_patients']:>9,}{100 * part['septic_rate']:>9.2f}%   {sources}"
        )
    print()
    print(f"Split written to  {paths['json']}")
    print(f"                  {paths['csv']}")
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
