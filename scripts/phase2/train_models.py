"""Train the six candidate algorithms on a snapshot, select and register the champion.

    python scripts/phase2/train_models.py --snapshot cycle0 --cycle cycle0
    python scripts/phase2/train_models.py --snapshot cycle0 --cycle cycle0 --models xgboost,lightgbm

Selection uses the PROMOTION cohort only (policy in configs/phase2.yaml,
fixed before any result was seen). The hold-out is not loaded.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.phase2 import registry, training  # noqa: E402
from src.phase2.config import REPORT_DIR, load_phase2_config, write_json  # noqa: E402

COLUMNS = ["algorithm", "execution_mode", "val_AUPRC", "val_AUROC", "val_Utility", "val_Precision", "val_Recall",
           "val_F1", "threshold", "calibration_utility", "tp", "fp", "fn", "tn", "train_seconds",
           "latency_ms_per_1k_rows", "model_size_mb", "train_peak_rss_gib", "run_id"]


def comparison_rows(results):
    rows = []
    for r in registry.rank(results):
        v = r["validation"]
        cm = v["ConfusionMatrix"]
        rows.append({
            "algorithm": r["algorithm"], "execution_mode": r["execution_mode"],
            "val_AUPRC": round(v["AUPRC"], 6), "val_AUROC": round(v["AUROC"], 6), "val_Utility": round(v["Utility"], 6),
            "val_Precision": round(v["Precision"], 6), "val_Recall": round(v["Recall"], 6), "val_F1": round(v["F1"], 6),
            "threshold": r["threshold"], "calibration_utility": round(r["calibration_utility"], 6),
            "tp": cm["tp"], "fp": cm["fp"], "fn": cm["fn"], "tn": cm["tn"], "train_seconds": r["train_seconds"],
            "latency_ms_per_1k_rows": r["latency_ms_per_1k_rows"], "model_size_mb": r["model_size_mb"],
            "train_peak_rss_gib": r["train_peak_rss_gib"], "run_id": r["run_id"],
        })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", default="cycle0")
    parser.add_argument("--cycle", default="cycle0")
    parser.add_argument("--models", default=None, help="Comma list; default: all six")
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args(argv)

    names = args.models.split(",") if args.models else None
    results = training.train_cycle(args.snapshot, args.cycle, names)
    rows = comparison_rows(results)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.cycle == "cycle0" else f"_{args.cycle}"
    with (REPORT_DIR / f"model_comparison{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(REPORT_DIR / f"model_comparison{suffix}.json", {
        "cycle_id": args.cycle, "snapshot_id": args.snapshot, "evaluation_cohort": "promotion (patient-disjoint)",
        "threshold_cohort": "calibration (patient-disjoint)", "auprc_definition": "sklearn average_precision_score",
        "rows": rows})
    write_json(REPORT_DIR / f"training_summary{suffix}.json", {
        "cycle_id": args.cycle, "snapshot_id": args.snapshot,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data": results[0]["data"] if results else None,
        "models": [{k: r[k] for k in ("algorithm", "execution_mode", "train_seconds", "train_peak_rss_gib",
                                       "model_size_mb", "params", "run_id")} for r in results]})

    if args.no_register or args.cycle != "cycle0":
        return 0
    winner, table = registry.select(results)
    decision = {"cycle_id": args.cycle, "policy": load_phase2_config()["selection"], "ranking": table,
                "decided_at": datetime.now(timezone.utc).isoformat()}
    if winner is None:
        decision["outcome"] = "no eligible model; nothing registered"
    else:
        version = registry.register(winner, f"Initial champion of {args.cycle}: {winner['algorithm']} "
                                             f"(best validation AUPRC among eligible candidates)")
        decision.update({"outcome": "registered and set as champion", "champion_algorithm": winner["algorithm"],
                         "champion_run_id": winner["run_id"], "registered_version": version,
                         "aliases": registry.set_champion(version),
                         "reason": "highest promotion-cohort AUPRC among eligible candidates"})
    write_json(REPORT_DIR / "champion_selection.json", decision)
    print(decision.get("outcome"), decision.get("champion_algorithm"), decision.get("registered_version"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
