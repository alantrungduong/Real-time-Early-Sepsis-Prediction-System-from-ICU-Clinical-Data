"""Phase 2 configuration and local paths."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.shared.paths import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2.yaml"

#: Patient-level and model-weight outputs. Git-ignored (see .gitignore).
DATA_DIR = Path(os.environ.get("SEPSIS_PHASE2_DATA", PROJECT_ROOT / "data" / "phase2"))
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase2"
#: Aggregate, publishable results.
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"

SPLIT_DIR = DATA_DIR / "splits"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
OUTCOME_DIR = DATA_DIR / "outcomes"
STATE_DIR = DATA_DIR / "state"
PREPROCESSOR_DIR = ARTIFACT_DIR / "preprocessor"
DEPLOYED_MODEL_FILE = ARTIFACT_DIR / "deployed_model.json"


@lru_cache(maxsize=1)
def load_phase2_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", load_phase2_config()["mlflow"]["tracking_uri"])


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def ensure_utf8_stdio() -> None:
    """MLflow prints emoji at run end; on Windows a redirected stdout defaults to
    cp1252 and that print raises UnicodeEncodeError, failing the run."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - not a reconfigurable text stream
            pass


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
