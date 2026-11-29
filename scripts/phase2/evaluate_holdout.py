"""Score the frozen hold-out ONCE with the already-selected champion.

    python scripts/phase2/evaluate_holdout.py

Run only after champion_selection.json exists. The result is reported, never
used to change the champion, thresholds or any pipeline setting.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json  # noqa: E402

from src.phase2 import evaluation, registry, snapshots  # noqa: E402
from src.phase2.config import REPORT_DIR, read_json, write_json  # noqa: E402
from src.phase2.serving import SepsisModel  # noqa: E402


def main() -> int:
    selection = read_json(REPORT_DIR / "champion_selection.json")
    if not selection or "registered_version" not in selection:
        raise SystemExit("No champion has been selected yet")
    out = REPORT_DIR / "holdout_evaluation.json"
    if out.is_file():
        raise SystemExit(f"{out} exists: the hold-out is evaluated once. Delete it deliberately to re-run.")
    version = selection["registered_version"]
    bundle, info = registry.download_bundle(version)
    model = SepsisModel.from_dir(bundle)
    holdout = snapshots.load_split_part("cycle0", "holdout")
    probabilities = model.predict_proba(holdout.X)
    full = evaluation.metrics(holdout.y, probabilities, holdout.groups, model.threshold)
    by_source = {}
    for source in sorted(set(holdout.keys["source"])):
        mask = (holdout.keys["source"] == source).to_numpy()
        by_source[f"Set{source}"] = evaluation.metrics(holdout.y[mask], probabilities[mask],
                                                      holdout.groups[mask], model.threshold)
    phase1 = json.loads((_ROOT / "artifacts/models/reference_baseline_v1/metrics.json").read_text())
    summary = {
        "phase2_champion": {"algorithm": model.algorithm, "registered_version": version,
                            "threshold": model.threshold, "AUPRC": full["AUPRC"], "AUROC": full["AUROC"],
                            "Utility": full["Utility"], "Precision": full["Precision"], "Recall": full["Recall"],
                            "F1": full["F1"]},
        "phase1_reference_baseline_v1": {k: phase1["Full"][k] for k in ("AUPRC", "AUROC", "Utility", "Precision",
                                                                         "Sensitivity", "F1")} | {"threshold": 0.45},
        "comparability_note": ("Same 8,067 hold-out patients. Phase 1 was trained on all 32,269 development "
                               "patients (Pandas, 7 h CV); the Phase 2 champion on a 5,000-patient subsample "
                               "with a refitted preprocessor. Different training volume — not a like-for-like "
                               "algorithm comparison."),
    }
    write_json(out, {"evaluated_at": datetime.now(timezone.utc).isoformat(), "cohort": "holdout_v1 (frozen)",
                     "n_rows": len(holdout), "n_patients": int(len(set(holdout.groups))),
                     "registered_version": version, "run_id": info["run_id"], "full": full,
                     "by_source": by_source, "summary": summary})
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
