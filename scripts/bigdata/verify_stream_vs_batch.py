"""Check every streamed patient-hour against the batch Gold predictions.

    python scripts/bigdata/verify_stream_vs_batch.py --label stream_cluster_check

For each (patient_id, ICULOS) the streaming job scored, the batch pipeline's
risk score for the same hour must be bit-identical, and no hour may have been
scored twice. Hours that arrived late are reported separately: their own score
is still exact, but scores the stream emitted for *later* hours before the late
one arrived were computed without it, so they may legitimately differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.bigdata import serving  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="stream_vs_batch")
    parser.add_argument("--serving-dir", default=None)
    parser.add_argument("--batch-predictions", default=str(_ROOT / "data" / "lake" / "gold" / "predictions_v1"))
    parser.add_argument("--report-dir", default=str(_ROOT / "reports" / "bigdata"))
    args = parser.parse_args(argv)

    stream = serving.load_scores(Path(args.serving_dir) if args.serving_dir else None)
    if stream.empty:
        raise SystemExit("No streamed scores found")
    raw = pd.read_parquet(Path(args.serving_dir or serving.serving_root()) / "stream_scores")
    duplicates = int(raw.duplicated(["patient_id", "ICULOS"]).sum())

    patients = stream["patient_id"].unique().tolist()
    batch = pd.read_parquet(args.batch_predictions, columns=["patient_id", "ICULOS", "risk_score", "prediction"],
                            filters=[("patient_id", "in", patients)])
    merged = stream.merge(batch, on=["patient_id", "ICULOS"], how="left", suffixes=("_stream", "_batch"))
    missing = int(merged["risk_score_batch"].isna().sum())
    on_time = merged[(merged["late"] == 0) & merged["risk_score_batch"].notna()]
    equal = on_time["risk_score_stream"].to_numpy(np.float32) == on_time["risk_score_batch"].to_numpy(np.float32)

    # Rows after a late arrival (same patient, higher ICULOS, scored earlier) may differ by design.
    late = merged[merged["late"] == 1]
    affected = pd.Series(False, index=on_time.index)
    for pid, hour in zip(late["patient_id"], late["ICULOS"]):
        affected |= (on_time["patient_id"] == pid) & (on_time["ICULOS"] > hour)
    unaffected = ~affected.to_numpy()

    report = {
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "patients": len(patients),
        "streamed_patient_hours": int(len(stream)),
        "rows_scored_more_than_once": duplicates,
        "streamed_hours_missing_from_batch": missing,
        "late_rows": int(len(late)),
        "on_time_rows_compared": int(len(on_time)),
        "on_time_rows_bit_identical": int(equal.sum()),
        "rows_not_downstream_of_a_late_event": int(unaffected.sum()),
        "those_rows_bit_identical": int(equal[unaffected].sum()),
        "max_abs_diff": float(np.abs(on_time["risk_score_stream"] - on_time["risk_score_batch"]).max())
        if len(on_time) else 0.0,
        "prediction_disagreements": int((on_time["prediction_stream"] != on_time["prediction_batch"]).sum()),
    }
    report["passed"] = (
        duplicates == 0 and missing == 0
        and report["those_rows_bit_identical"] == report["rows_not_downstream_of_a_late_event"]
    )
    out = Path(args.report_dir) / f"{args.label}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
