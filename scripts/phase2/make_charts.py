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
META: dict[str, dict] = {}  # per figure: phase, workload, cohort, configuration, source file


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _n(value) -> str:
    """Vietnamese thousands separator (1.552.210)."""
    return f"{value:,}".replace(",", ".") if isinstance(value, int) else "?"


def _bar(ax, labels, values, title, xlabel, highlight=None, fmt="{:.3f}"):
    colors = ["#d62728" if label == highlight else "#4c78a8" for label in labels]
    bars = ax.barh(labels, values, color=colors)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9)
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
    data = (_load(P2 / "training_summary.json") or {}).get("data", {})
    snap = comparison["snapshot_id"]
    sub = f"Phase 2 · cohort promotion ({_n(data.get('promotion_patients'))} bệnh nhân) · snapshot {snap}"
    train_sub = (f"Phase 2 · fit trên snapshot {snap} train ({_n(data.get('train_patients'))} bệnh nhân,\n"
                 f"{_n(data.get('train_rows'))} giờ) · đơn máy, 4 luồng")
    for key, title, label in [("val_AUPRC", "AUPRC (average precision)", "AUPRC"), ("val_AUROC", "AUROC", "AUROC"),
                              ("val_Utility", "Normalized Clinical Utility", "Utility"),
                              ("train_seconds", "Thời gian huấn luyện", "giây")]:
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        _bar(ax, names, [r[key] for r in rows], f"{title}\n{train_sub if key == 'train_seconds' else sub}", label,
             champ, "{:.1f}" if key == "train_seconds" else "{:.3f}")
        fig.tight_layout()
        path = OUT / f"p2_{key}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
        META[path.name] = {"phase": 2, "workload": "train" if key == "train_seconds" else "evaluation",
                           "cohort": f"cycle0 train ({data.get('train_patients')} patients)" if key == "train_seconds"
                           else f"promotion ({data.get('promotion_patients')} patients)",
                           "config": "single-node native, max_threads 4", "source": "model_comparison.json"}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.27
    xs = range(len(names))
    for i, (key, label) in enumerate([("val_Precision", "Precision"), ("val_Recall", "Recall"), ("val_F1", "F1")]):
        ax.bar([x + (i - 1) * width for x in xs], [r[key] for r in rows], width, label=label)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_title(f"Precision / Recall / F1 tại ngưỡng của từng model (chọn trên calibration)\n{sub}", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "p2_precision_recall_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)
    META[path.name] = {"phase": 2, "workload": "evaluation", "cohort": f"promotion ({data.get('promotion_patients')} "
                       "patients)", "config": "threshold per model from calibration cohort",
                       "source": "model_comparison.json"}


P1_ENGINES = {
    "Pandas": "Pandas (1 tiến trình, host Windows)",
    "Spark local[*]": "Spark local[*] (12 luồng, host Windows)",
    "Spark cluster": "Spark cluster (2 worker × 2 core, Docker)",
}


def benchmark_charts(made, missing):
    entries = []
    for name, engine in [("scaling_pandas_1x.json", P1_ENGINES["Pandas"]),
                         ("scaling_pandas_5x.json", P1_ENGINES["Pandas"]),
                         ("scaling_spark_local.json", P1_ENGINES["Spark local[*]"]),
                         ("scaling_spark_cluster_1x5x.json", P1_ENGINES["Spark cluster"]),
                         ("scaling_spark_cluster_10x.json", P1_ENGINES["Spark cluster"])]:
        data = _load(BD / name)
        if not data:
            missing.append(f"benchmark source {name}")
            continue
        for stage in data.get("stages") or data.get("results") or []:
            if "scale" in stage and "seconds" in stage:
                entries.append((engine, int(stage["scale"]), float(stage["seconds"]), float(stage.get("rows_per_sec", 0))))
    if not entries:
        return
    entries = sorted(set(entries))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for engine in sorted({e[0] for e in entries}):
        points = sorted((s, t, r) for en, s, t, r in entries if en == engine)
        a1.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=engine)
        a2.plot([p[0] for p in points], [p[2] for p in points], marker="o", label=engine)
    a1.set(title="Thời gian xử lý theo quy mô dữ liệu", xlabel="quy mô (× corpus 1.552.210 dòng)", ylabel="giây")
    a2.set(title="Thông lượng theo quy mô dữ liệu", xlabel="quy mô (× corpus 1.552.210 dòng)", ylabel="dòng / giây")
    for ax in (a1, a2):
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Phase 1 (10/2026) · Silver → 415 đặc trưng → model Phase 1 đóng băng, không ghi đĩa · "
                 "dữ liệu nhân bản k lần · một máy vật lý", fontsize=9)
    fig.tight_layout()
    path = OUT / "p1_pandas_vs_spark_scalability.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)
    META[path.name] = {"phase": 1, "workload": "Silver -> 415 features -> frozen Phase 1 XGBoost, no sink",
                       "cohort": "full corpus replicated 1x-20x", "config": list(P1_ENGINES.values()),
                       "source": "reports/bigdata/scaling_*.json"}


def resource_chart(made, missing):
    data = _load(P2 / "resource_benchmark.json")
    if not data or not data.get("runs"):
        missing.append("resource scalability (resource_benchmark.json not executed)")
        return
    runs = [r for r in data["runs"] if r.get("status") == "ok"]
    failed = [r for r in data["runs"] if r.get("status") != "ok"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = [f"{r['executors']} executor × {r['executor_cores']} core" for r in runs]
    _bar(ax, labels, [r["seconds"] for r in runs],
         "Phase 2 (11/2026) · cùng workload 1x (1.552.210 dòng):\nHDFS Silver → 415 đặc trưng → model, không ghi "
         "đĩa\nexecutor 1 GB · cụm Docker trên một máy", "giây", fmt="{:.1f}")
    if failed:
        note = "; ".join(f"{r['total_cores']} core ({r['executor_cores']}/executor): không hoàn tất, không có số đo"
                         for r in failed)
        fig.text(0.01, 0.01, f"Chưa đo được: {note} (thiếu RAM)", fontsize=7, color="#a33")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = OUT / "p2_resource_scaling.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)
    META[path.name] = {"phase": 2, "workload": data.get("workload"), "cohort": "full corpus 1x",
                       "config": labels + [f"{r['total_cores']} cores: not completed" for r in failed],
                       "source": "resource_benchmark.json",
                       "not_comparable_with": "p1_pandas_vs_spark_scalability.png (different period, executor memory, "
                                              "host load)"}


def retraining_chart(made, missing):
    data = _load(P2 / "retraining_summary.json")
    cycles = [c for c in (data or {}).get("cycles", []) if c.get("status") == "completed"]
    if not cycles:
        missing.append("retraining chart (no completed cycle)")
        return
    for cycle in cycles:
        rows = cycle["comparison"]
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        labels = [f"{r['role']}: {r['algorithm']}" for r in rows]
        n_replay = cycle.get("replay_patients_in_snapshot")
        _bar(ax, labels, [r["val_AUPRC"] for r in rows],
             f"Phase 2 retraining {cycle['cycle_id']} · AUPRC trên cùng cohort promotion\n"
             f"ứng viên fit trên snapshot {cycle['cycle_id']}:\ntrain cycle0 + {n_replay} bệnh nhân replay có nhãn trễ",
             f"AUPRC  |  quyết định: {cycle['decision'][:45]}")
        fig.tight_layout()
        path = OUT / f"p2_retraining_{cycle['cycle_id']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
        META[path.name] = {"phase": 2, "workload": "retraining comparison", "cohort": "promotion",
                           "config": f"snapshot {cycle['cycle_id']}", "source": "retraining_summary.json"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    made, missing = [], []
    model_charts(made, missing)
    benchmark_charts(made, missing)
    resource_chart(made, missing)
    retraining_chart(made, missing)
    (OUT / "INDEX.json").write_text(json.dumps({"generated": [p.name for p in made], "unavailable": missing,
                                                "figures": META}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("generated:", *[p.name for p in made], sep="\n  ")
    print("unavailable:", *missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
