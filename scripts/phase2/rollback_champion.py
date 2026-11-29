"""Roll the MLflow champion alias back to the previous champion.

    python scripts/phase2/rollback_champion.py            # swap champion <-> previous_champion
    python scripts/phase2/rollback_champion.py --show     # print aliases only

The streaming job keeps serving its pinned version until it is restarted with
--model-uri models:/sepsis_prediction_model@champion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.phase2 import registry  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    aliases = {a: registry.alias_version(a) for a in (registry.CHAMPION, registry.PREVIOUS, registry.CHALLENGER)}
    if args.show:
        print(json.dumps(aliases, indent=2))
        return 0
    print(json.dumps(registry.rollback(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
