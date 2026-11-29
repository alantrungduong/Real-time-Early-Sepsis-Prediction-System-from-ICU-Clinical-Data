"""Start the local MLflow Tracking Server + Model Registry (SQLite backend, local artifact store).

    python scripts/phase2/start_mlflow.py            # http://127.0.0.1:5000

Both locations are passed as proper URIs built with ``Path.as_uri()``. A bare
Windows path such as ``D:/...`` is parsed by MLflow as a URI with scheme
``d:``; every artifact upload then fails with HTTP 500 and the client retries
with back-off, which looks like a hung training job.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "mlops" / "mlflow"


def command(host: str, port: int) -> list[str]:
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "artifacts").mkdir(exist_ok=True)
    backend = "sqlite:///" + (STORE / "mlflow.db").resolve().as_posix()
    artifacts = (STORE / "artifacts").resolve().as_uri()  # file:///D:/... on Windows
    return [sys.executable, "-m", "mlflow", "server", "--backend-store-uri", backend,
            "--artifacts-destination", artifacts, "--host", host, "--port", str(port), "--workers", "1"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args(argv)
    cmd = command(args.host, args.port)
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
