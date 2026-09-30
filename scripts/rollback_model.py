"""Point the active model manifest back at a previously registered version.

    python -m scripts.rollback_model --list
    python -m scripts.rollback_model --to model_20260930_020000

Nothing is deleted: the model being rolled away from stays registered and can be
promoted again. The decision is appended to the retraining history log.
"""

from __future__ import annotations

import argparse
import sys

from src.pipelines.config import load_config, resolve_project_path
from src.pipelines.registry.model_registry import (
    list_model_versions,
    read_current_model,
    rollback_model,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="Show registered model versions")
    group.add_argument("--to", metavar="VERSION", help="Model version to activate")
    args = parser.parse_args(argv)

    config = load_config()
    model_root = resolve_project_path(config["model_registry"]["root_dir"])
    pointer = resolve_project_path(config["model_registry"]["current_model_file"])
    history = resolve_project_path(config["logging"]["history_file"])

    current = read_current_model(pointer) or {}
    active = current.get("model_version")

    if args.list:
        versions = list_model_versions(model_root)
        if not versions:
            print(f"No registered models under {model_root}")
            return 1
        for version in versions:
            print(f"{'* ' if version == active else '  '}{version}")
        print(f"\n* = currently active (per {pointer})")
        return 0

    try:
        record = rollback_model(model_root, pointer, args.to, history_file=history)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Rollback failed: {exc}", file=sys.stderr)
        return 1

    if not record["changed"]:
        print(f"{args.to} was already active; manifest rewritten unchanged.")
    else:
        print(f"Rolled back {record['previous_version']} -> {record['new_version']}")
    print(f"  pipeline  : {record['pipeline']}")
    print(f"  threshold : {record['threshold']}")
    print(f"  manifest  : {record['current_model_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
