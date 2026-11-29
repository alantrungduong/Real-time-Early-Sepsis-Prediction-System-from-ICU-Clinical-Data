"""Report charts generated ONLY from measured result files (reports/bigdata, reports/phase2).

    python scripts/phase2/make_charts.py

A chart whose source file is missing is skipped and listed as unavailable;
no value is ever filled in by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
P2 = _ROOT / "reports" / "phase2"
BD = _ROOT / "reports" / "bigdata"
OUT = P2 / "figures"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _bar(ax, labels, values, title, xlabel, highlight=None, fmt="{:.3f}"):
    colors = ["#d62728" if label == highlight else "#4c78a8" for label in labels]
    bars = ax.barh(labels, values, color=colors)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, " " + fmt.format(value), va="center", fontsize=8)
    ax.margins(x=0.18)


def model_charts(made, missing):
    comparison = _load(P2 / "model_comparison.json")
    selection = _load(P2 / "champion_selection.json") or {}
    if not comparison:
        missing.append("six-model charts (model_comparison.json missing)")
        return
    rows = comparison["rows"]
    champ = selection.get("champion_algorithm")
    names = [r["algorithm"] for r in rows]
    sub = f"promotion cohort, snapshot {comparison['snapshot_id']}"
    for key, title, label in [("val_AUPRC", "AUPRC (average precision)", "AUPRC"), ("val_AUROC", "AUROC", "AUROC"),
                              ("val_Utility", "Normalized Clinical Utility", "Utility"),
                              ("train_seconds", "Training time", "seconds")]:
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        _bar(ax, names, [r[key] for r in rows], f"{title} — {sub}", label, champ,
             "{:.1f}" if key == "train_seconds" else "{:.3f}")
        fig.tight_layout()
        path = OUT / f"p2_{key}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.27
    xs = range(len(names))
    for i, (key, label) in enumerate([("val_Precision", "Precision"), ("val_Recall", "Recall"), ("val_F1", "F1")]):
        ax.bar([x + (i - 1) * width for x in xs], [r[key] for r in rows], width, label=label)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_title(f"Precision / Recall / F1 at each model's calibrated threshold — {sub}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "p2_precision_recall_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)


def benchmark_charts(made, missing):
    entries = []
    for name, engine in [("scaling_pandas_1x.json", "Pandas"), ("scaling_pandas_5x.json", "Pandas"),
                         ("scaling_spark_local.json", "Spark local[*]"),
                         ("scaling_spark_cluster_1x5x.json", "Spark cluster"),
                         ("scaling_spark_cluster_10x.json", "Spark cluster")]:
        data = _load(BD / name)
        if not data:
            missing.append(f"benchmark source {name}")
            continue
        for stage in data.get("stages", []):
            if "scale" in stage and "seconds" in stage:
                entries.append((engine, int(stage["scale"]), float(stage["seconds"]), float(stage.get("rows_per_sec", 0))))
    if not entries:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for engine in sorted({e[0] for e in entries}):
        points = sorted((s, t, r) for en, s, t, r in entries if en == engine)
        a1.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=engine)
        a2.plot([p[0] for p in points], [p[2] for p in points], marker="o", label=engine)
    a1.set(title="Processing time vs data scale (measured)", xlabel="scale (× corpus)", ylabel="seconds")
    a2.set(title="Throughput vs data scale (measured)", xlabel="scale (× corpus)", ylabel="rows / s")
    for ax in (a1, a2):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = OUT / "p1_pandas_vs_spark_scalability.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)


def resource_chart(made, missing):
    data = _load(P2 / "resource_benchmark.json")
    if not data or not data.get("runs"):
        missing.append("resource scalability (resource_benchmark.json not executed)")
        return
    runs = [r for r in data["runs"] if r.get("status") == "ok"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = [f"{r['executors']} exec × {r['executor_cores']} cores" for r in runs]
    _bar(ax, labels, [r["seconds"] for r in runs], "Cùng khối lượng 1x (1.552.210 dòng), khác số core executor",
         "seconds", fmt="{:.1f}")
    fig.tight_layout()
    path = OUT / "p2_resource_scaling.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)


def retraining_chart(made, missing):
    data = _load(P2 / "retraining_summary.json")
    cycles = [c for c in (data or {}).get("cycles", []) if c.get("status") == "completed"]
    if not cycles:
        missing.append("retraining chart (no completed cycle)")
        return
    for cycle in cycles:
        rows = cycle["comparison"]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        labels = [f"{r['role']}: {r['algorithm']}" for r in rows]
        _bar(ax, labels, [r["val_AUPRC"] for r in rows],
             f"{cycle['cycle_id']} — AUPRC trên cohort promotion", f"AUPRC  |  quyết định: {cycle['decision'][:45]}")
        fig.tight_layout()
        path = OUT / f"p2_retraining_{cycle['cycle_id']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    made, missing = [], []
    model_charts(made, missing)
    benchmark_charts(made, missing)
    resource_chart(made, missing)
    retraining_chart(made, missing)
    (OUT / "INDEX.json").write_text(json.dumps({"generated": [p.name for p in made], "unavailable": missing},
                                               indent=2), encoding="utf-8")
    print("generated:", *[p.name for p in made], sep="\n  ")
    print("unavailable:", *missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
