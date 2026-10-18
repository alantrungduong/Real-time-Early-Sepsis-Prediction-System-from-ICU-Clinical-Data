"""Pandas <-> PySpark parity over a whole split, family by family.

    python scripts/bigdata/parity_report.py --split holdout

The test suite checks parity on a ~145-patient sample on every run; this
measures it once over a full split and records the result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.bigdata.inference import load_frozen_model  # noqa: E402
from src.bigdata.parity import run_parity  # noqa: E402
from src.bigdata.session import get_spark  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["holdout", "development"], default="holdout")
    parser.add_argument("--model-dir", default=str(_ROOT / "artifacts" / "models" / "reference_baseline_v1"))
    parser.add_argument("--report-dir", default=str(_ROOT / "reports" / "bigdata"))
    args = parser.parse_args(argv)

    from src.pipelines.config import load_config, resolve_project_path
    from src.pipelines.splits.holdout import DEVELOPMENT, HOLDOUT, load_split, split_patient_ids

    config = load_config()
    table, _ = load_split(resolve_project_path(config["holdout"]["manifest_dir"]), config["holdout"]["split_version"])
    wanted = split_patient_ids(table, HOLDOUT if args.split == "holdout" else DEVELOPMENT)
    paths = sorted((p for p in (_ROOT / "data" / "raw").rglob("*.psv") if p.stem in wanted), key=lambda p: p.stem)

    model = load_frozen_model(args.model_dir)
    spark = get_spark(f"parity-{args.split}", ui=False)
    started = time.time()
    report = run_parity(spark, paths, model)
    spark.stop()
    report.update({
        "label": f"parity_{args.split}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "seconds": round(time.time() - started, 1),
    })
    out = Path(args.report_dir) / f"parity_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_patients", "n_rows", "keys_identical", "lookback_matrix",
                                             "predictions")}, indent=1, default=str))
    for family, stats in report["families"].items():
        print(f"  {family:<17} null_mismatch={stats['null_mismatches']:<3} max_abs={stats['max_abs_diff']:.3e} "
              f"max_rel={stats['max_rel_diff']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
