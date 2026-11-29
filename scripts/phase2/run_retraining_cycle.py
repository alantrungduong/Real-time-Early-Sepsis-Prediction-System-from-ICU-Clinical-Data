"""Run one retraining cycle by hand (the Airflow DAG calls the same function).

    python scripts/phase2/run_retraining_cycle.py --kafka localhost:9094
    python scripts/phase2/run_retraining_cycle.py --models xgboost,lightgbm,catboost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.phase2 import retraining  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cycle", default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--kafka", default=None, help="bootstrap servers for icu.outcomes")
    parser.add_argument("--force", action="store_true", help="ignore the minimum-new-data gate")
    args = parser.parse_args(argv)
    record = retraining.run_cycle(args.cycle, args.models.split(",") if args.models else None, args.kafka, args.force)
    print(json.dumps({k: record.get(k) for k in ("cycle_id", "status", "decision", "reasons",
                                                 "new_labelled_patients", "challenger_version")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
