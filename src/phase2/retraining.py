"""One automated retraining cycle (called by the Airflow DAG and by the CLI).

discover → quality-check → eligibility → immutable snapshot → train → compare
with the current champion on the SAME promotion cohort → promote or retain →
report. Each step is idempotent:

* a snapshot is identified by the hash of its training patient set; an
  identical set reuses the existing snapshot and does not retrain;
* labelled replay patients are marked ingested only after the cycle succeeds;
* every decision (promotion or rejection) is appended to
  ``reports/phase2/retraining_summary.json``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.phase2 import evaluation, outcomes, registry, snapshots, splits
from src.phase2.config import REPORT_DIR, SNAPSHOT_DIR, load_phase2_config, read_json, sha256_json, write_json
from src.phase2.serving import SepsisModel

SUMMARY = REPORT_DIR / "retraining_summary.json"


_ATTEMPT_KEYS = ("started_at", "trigger", "labelled_patients_total", "new_labelled_patients", "reasons")


def _attempt(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record.get(k) for k in _ATTEMPT_KEYS}


def _append_summary(record: dict[str, Any]) -> None:
    """Upsert a cycle record. Skips never erase earlier evidence: repeated skips of the
    same pending cycle accumulate in ``attempts``; a cycle that later completes keeps
    them as ``skipped_attempts``."""
    summary = read_json(SUMMARY, {"cycles": []}) or {"cycles": []}
    prior = next((c for c in summary["cycles"] if c["cycle_id"] == record["cycle_id"]), None)
    if prior is not None and prior.get("status") == "skipped":
        history = prior.get("attempts") or [_attempt(prior)]
        if record.get("status") == "skipped":
            record = {**record, "attempts": history + [_attempt(record)]}
        else:
            record = {**record, "skipped_attempts": history}
    summary["cycles"] = [c for c in summary["cycles"] if c["cycle_id"] != record["cycle_id"]] + [record]
    summary["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json(SUMMARY, summary)


def eligibility(discovered: dict[str, Any] | None = None, cycle_id: str | None = None,
                force: bool = False, trigger: str = "cli") -> tuple[bool, dict[str, Any]]:
    """Single source of truth for the retraining gate (used by the DAG and by ``run_cycle``).

    Returns ``(eligible, record)``. When not eligible, the skip is written to
    ``retraining_summary.json`` before returning, so every skipped run leaves evidence.
    """
    ledger = outcomes.labelled_patients()
    state = outcomes.ingested_state()
    labelled = sorted(ledger["patient_id"].astype(str).unique())
    new = [p for p in labelled if p not in state]
    previous_cycles = (read_json(SUMMARY, {"cycles": []}) or {"cycles": []})["cycles"]
    cycle_id = cycle_id or f"cycle{1 + sum(1 for c in previous_cycles if c.get('status') == 'completed')}"
    minimum = int(load_phase2_config()["retraining"]["min_new_patients"])
    record: dict[str, Any] = {"cycle_id": cycle_id, "started_at": datetime.now(timezone.utc).isoformat(),
                              "trigger": trigger, "discovery": discovered,
                              "labelled_patients_total": len(labelled), "new_labelled_patients": len(new),
                              "min_new_patients": minimum}
    if len(new) < minimum and not force:
        record.update({"status": "skipped", "decision": "retain current champion",
                       "reasons": [f"only {len(new)} new labelled patients (< {minimum})"]})
        _append_summary(record)
        return False, record
    return True, record


def discover(kafka_bootstrap: str | None = None) -> dict[str, Any]:
    result = {"files": outcomes.ingest_inbox()}
    if kafka_bootstrap:
        try:
            result["kafka"] = outcomes.ingest_kafka(kafka_bootstrap)
        except Exception as error:  # noqa: BLE001 - recorded, cycle continues on what is in the ledger
            result["kafka"] = {"error": str(error)}
    return result


def quality_check(ledger: pd.DataFrame, patient_ids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Join delayed labels to the replay-pool features exported from HDFS Gold; verify completeness."""
    pool = snapshots.read_part(SNAPSHOT_DIR / "cycle0" / "replay_pool", set(patient_ids))
    labels = []
    for row in ledger[ledger["patient_id"].isin(patient_ids)].itertuples():
        for hour, value in json.loads(row.labels_json):
            labels.append((row.patient_id, int(hour), int(value)))
    label_frame = pd.DataFrame(labels, columns=["patient_id", "ICULOS", "SepsisLabel"])
    keys = pool.keys.reset_index().merge(label_frame, on=["patient_id", "ICULOS"], how="outer", indicator=True)
    problems = []
    missing_features = keys[keys["_merge"] == "right_only"]["patient_id"].unique().tolist()
    missing_labels = keys[keys["_merge"] == "left_only"]["patient_id"].unique().tolist()
    if missing_features:
        problems.append(f"{len(missing_features)} patients have labelled hours without Gold features")
    if missing_labels:
        problems.append(f"{len(missing_labels)} patients have Gold hours without a delayed label")
    bad = set(missing_features) | set(missing_labels)
    joined = keys[(keys["_merge"] == "both") & ~keys["patient_id"].isin(bad)].sort_values("index")
    part_keys = pool.keys.loc[joined["index"].to_numpy()].copy()
    part_keys["SepsisLabel"] = joined["SepsisLabel"].to_numpy(dtype=np.int32)
    features = pool.X[joined["index"].to_numpy()]
    return part_keys.assign(_features=list(features)), problems


def _write_labelled_part(path, frame: pd.DataFrame) -> None:
    matrix = np.stack(frame["_features"].to_numpy()).astype(np.float32)
    table = pa.table({
        "patient_id": frame["patient_id"].astype(str).to_numpy(), "ICULOS": frame["ICULOS"].to_numpy(np.int32),
        "source": frame["source"].astype(str).to_numpy(), "p2_cohort": frame["p2_cohort"].astype(str).to_numpy(),
        "SepsisLabel": frame["SepsisLabel"].to_numpy(np.int32),
        "features": pa.FixedSizeListArray.from_arrays(pa.array(matrix.ravel()), matrix.shape[1]).cast(
            pa.list_(pa.float32())),
    })
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path / "part-0.parquet")


def evaluate_bundle(bundle_dir, promotion: snapshots.Part) -> dict[str, Any]:
    model = SepsisModel.from_dir(bundle_dir)
    probabilities = model.predict_proba(promotion.X)
    return {"validation": evaluation.metrics(promotion.y, probabilities, promotion.groups, model.threshold),
            "latency_ms_per_1k_rows": evaluation.latency_ms_per_1k(model, promotion.X),
            "algorithm": model.algorithm, "threshold": model.threshold}


def run_cycle(cycle_id: str | None = None, model_names: list[str] | None = None,
              kafka_bootstrap: str | None = None, force: bool = False,
              trigger: str = "cli") -> dict[str, Any]:
    from src.phase2 import training

    cfg = load_phase2_config()
    discovered = discover(kafka_bootstrap)
    eligible, record = eligibility(discovered, cycle_id, force, trigger)
    if not eligible:
        return record
    cycle_id = record["cycle_id"]
    ledger = outcomes.labelled_patients()
    labelled = sorted(ledger["patient_id"].astype(str).unique())
    previous_cycles = (read_json(SUMMARY, {"cycles": []}) or {"cycles": []})["cycles"]

    # Every labelled replay patient so far (cumulative), checked against Gold.
    part, problems = quality_check(ledger, labelled)
    record["quality_problems"] = problems
    forbidden = set(part["p2_cohort"]) - {"replay_w1", "replay_w2"}
    if forbidden:
        raise RuntimeError(f"Replay snapshot contains forbidden cohorts {forbidden}")
    usable = sorted(part["patient_id"].unique())
    training_hash = sha256_json({"base": "cycle0/train", "replay": usable})
    for c in previous_cycles:
        if c.get("training_set_sha256") == training_hash and c.get("status") == "completed" and not force:
            record.update({"status": "skipped", "decision": "retain current champion",
                           "reasons": [f"training set identical to {c['cycle_id']}; no retraining"]})
            _append_summary(record)
            return record

    snap_dir = SNAPSHOT_DIR / cycle_id
    _write_labelled_part(snap_dir / "replay_labelled", part)
    base = snapshots.snapshot_manifest("cycle0")
    manifest = {**{k: base[k] for k in ("dataset_version", "split_version", "split_sha256", "preprocessing_version",
                                        "feature_schema_sha256", "n_features", "source_gold_path", "source_is_hdfs")},
                "snapshot_id": cycle_id, "created_at": datetime.now(timezone.utc).isoformat(),
                "training_sources": [{"snapshot": "cycle0", "part": "train"},
                                     {"snapshot": cycle_id, "part": "replay_labelled"}],
                "replay_patients": len(usable), "replay_rows": int(len(part)),
                "replay_positive_rows": int(part["SepsisLabel"].sum()),
                "labels_from": "delayed outcome ledger (icu.outcomes)", "features_from": "HDFS Gold features_p2",
                "training_set_sha256": training_hash}
    write_json(snap_dir / "manifest.json", manifest)
    record.update({"snapshot_id": cycle_id, "training_set_sha256": training_hash,
                   "replay_patients_in_snapshot": len(usable), "replay_rows_in_snapshot": int(len(part))})

    results = training.train_cycle(cycle_id, cycle_id, model_names)
    promotion = snapshots.load_split_part("cycle0", "promotion")

    champion_version = registry.alias_version(registry.CHAMPION)
    champion_bundle, champion_info = registry.download_bundle(champion_version)
    champion_eval = evaluate_bundle(champion_bundle, promotion)
    winner, table = registry.select(results)
    policy = cfg["selection"]
    comparison = [{"role": f"champion v{champion_version}", "algorithm": champion_eval["algorithm"],
                   "val_AUPRC": champion_eval["validation"]["AUPRC"], "val_Utility": champion_eval["validation"]["Utility"]}]
    comparison += [{"role": "candidate", "algorithm": r["algorithm"], "val_AUPRC": r["val_AUPRC"],
                    "val_Utility": r["val_Utility"], "eligible": r["eligible"]} for r in table]
    reasons, decision = [], "retain current champion"
    if winner is None:
        reasons.append("no eligible candidate")
    else:
        gain = winner["validation"]["AUPRC"] - champion_eval["validation"]["AUPRC"]
        utility_drop = champion_eval["validation"]["Utility"] - winner["validation"]["Utility"]
        reasons.append(f"best candidate {winner['algorithm']}: AUPRC gain {gain:+.5f} "
                       f"(need >= {policy['promotion_min_auprc_gain']}), Utility drop {utility_drop:+.5f} "
                       f"(allow <= {policy['promotion_max_utility_drop']})")
        version = registry.register(winner, f"{cycle_id} challenger: {winner['algorithm']}")
        record["challenger_version"] = version
        bundle, _ = registry.download_bundle(version)
        smoke = SepsisModel.from_dir(bundle).predict_proba(promotion.X[:16])
        passes = (gain >= float(policy["promotion_min_auprc_gain"])
                  and utility_drop <= float(policy["promotion_max_utility_drop"]) and len(smoke) == 16)
        if passes:
            record["aliases"] = registry.set_champion(version)
            decision = f"promote {winner['algorithm']} v{version} to champion"
        else:
            registry.set_challenger(version)
            decision = f"retain champion v{champion_version}; {winner['algorithm']} v{version} kept as challenger"
    outcomes.mark_ingested(usable, cycle_id)
    record.update({"status": "completed", "decision": decision, "reasons": reasons, "comparison": comparison,
                   "champion_before": {"version": champion_version, **champion_eval["validation"]},
                   "models_retrained": [r["algorithm"] for r in results],
                   "finished_at": datetime.now(timezone.utc).isoformat()})
    _append_summary(record)
    return record
