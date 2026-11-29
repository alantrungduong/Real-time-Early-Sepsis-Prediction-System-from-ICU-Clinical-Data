"""Drain delayed outcomes into the validated ledger (Kafka icu.outcomes and/or the inbox).

    python scripts/phase2/collect_outcomes.py --kafka localhost:9094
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
    parser.add_argument("--kafka", default=None)
    args = parser.parse_args(argv)
    print(json.dumps(retraining.discover(args.kafka), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
