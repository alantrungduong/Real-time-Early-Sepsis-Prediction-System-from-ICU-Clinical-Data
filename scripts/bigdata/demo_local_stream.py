"""One-command streaming demo without Docker or Kafka.

    python scripts/bigdata/demo_local_stream.py --patients 25 --hour-interval 3
    streamlit run app/streamlit_app.py      # then open "Real-time pipeline"

Starts the Structured Streaming job on a local Spark session with the
JSON-lines directory source, then drip-feeds hold-out patients into that
directory one simulated ICU hour at a time. The dashboard picks the scores up
from the serving directory as they are written.

This is the local fallback. The Docker stack runs the same job against Kafka
and a standalone cluster (docs/RUNBOOK_BIGDATA.md).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bigdata.stream_producer import holdout_patients, interleave, load_events  # noqa: E402
from src.bigdata.streaming import to_json_event  # noqa: E402

DEMO_ROOT = _ROOT / "data" / "lake_demo"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patients", type=int, default=25)
    parser.add_argument("--max-hours", type=int, default=48)
    parser.add_argument("--hour-interval", type=float, default=3.0, help="Seconds per simulated ICU hour")
    parser.add_argument("--duplicate-every", type=int, default=40)
    parser.add_argument("--late-every", type=int, default=0)
    parser.add_argument("--keep", action="store_true", help="Keep output of a previous demo run")
    args = parser.parse_args(argv)

    input_dir = DEMO_ROOT / "stream_input"
    serving = _ROOT / "data" / "lake" / "serving"
    if not args.keep:
        # Only the demo's own directories; never the batch lake.
        for path in (DEMO_ROOT, serving):
            shutil.rmtree(path, ignore_errors=True)
    input_dir.mkdir(parents=True, exist_ok=True)

    timelines = load_events(holdout_patients(args.patients), _ROOT / "data" / "raw", args.max_hours)
    by_hour: dict[int, list[str]] = {}
    for hour, event, sequence in interleave(timelines, args.late_every, args.duplicate_every):
        by_hour.setdefault(hour, []).append(to_json_event(event, sequence))

    job = subprocess.Popen(
        [sys.executable, str(_ROOT / "scripts" / "bigdata" / "run_streaming.py"),
         "--label", "demo_local_stream", "--source", "files", "--input-dir", str(input_dir),
         "--lake-root", DEMO_ROOT.as_posix(), "--serving-dir", serving.as_posix(),
         # Two state partitions: on Windows every task starts a fresh Python
         # worker (no fork), so fewer tasks per micro-batch means lower latency.
         "--master", "local[4]", "--partitions", "2", "--trigger-seconds", "3", "--max-files", "5",
         # No idle-patient eviction in a short demo: the processing-time timeout
         # makes Spark run a no-data batch every trigger, which a timed stop then
         # interrupts. The long-running Docker job keeps the timeout.
         "--timeout-minutes", "0",
         "--run-seconds", str(int(len(by_hour) * args.hour_interval + 60))],
        cwd=_ROOT,
    )
    print(f"Streaming job started (pid {job.pid}); feeding {len(timelines)} patients, "
          f"{sum(len(v) for v in by_hour.values())} events over {len(by_hour)} ICU hours.")
    time.sleep(25)  # JVM start-up
    try:
        for hour, lines in sorted(by_hour.items()):
            target = input_dir / f"hour_{hour:04d}.jsonl"
            # Spark's file source skips names starting with "." or "_", so the
            # half-written staging file is invisible until the atomic rename.
            staging = input_dir / f".{target.name}.inprogress"
            staging.write_text("\n".join(lines) + "\n", encoding="utf-8")
            staging.replace(target)
            print(f"  ICU hour {hour:3d}: {len(lines)} events", flush=True)
            time.sleep(args.hour_interval)
        return job.wait()
    except KeyboardInterrupt:
        job.terminate()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
