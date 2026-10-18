"""Locations of the Bronze / Silver / Gold zones.

``SEPSIS_LAKE_ROOT`` selects the backing store: a local directory (default
``data/lake``, on the same drive as the repository) or an HDFS URI such as
``hdfs://namenode:9000/sepsis``. Callers only ever see URI strings, so the same
job code runs against either.
"""

from __future__ import annotations

import os

from src.shared.paths import PROJECT_ROOT

ZONES = ("bronze", "silver", "gold")


def lake_root() -> str:
    root = os.environ.get("SEPSIS_LAKE_ROOT")
    if root:
        return root.rstrip("/")
    return (PROJECT_ROOT / "data" / "lake").as_posix()


def zone_path(zone: str, dataset: str, root: str | None = None) -> str:
    if zone not in ZONES:
        raise ValueError(f"Unknown lake zone {zone!r}; expected one of {ZONES}")
    return f"{(root or lake_root()).rstrip('/')}/{zone}/{dataset}"


def is_hdfs(path: str) -> bool:
    return path.startswith("hdfs://")
