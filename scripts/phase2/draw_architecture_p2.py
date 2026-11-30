"""Draw the Phase 1 + Phase 2 architecture -> docs/figures/architecture_phase2.png.

    python scripts/phase2/draw_architecture_p2.py

Same visual language as scripts/bigdata/draw_architecture.py; the Mermaid
source of the same diagram is in docs/FINAL_SYSTEM_ARCHITECTURE.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.bigdata.draw_architecture import COLORS, arrow, box  # noqa: E402

OUT = _ROOT / "docs" / "figures" / "architecture_phase2.png"


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    ax.text(8, 9.35, "Hệ thống Big Data + MLOps cảnh báo sớm nhiễm khuẩn huyết (Phase 1 + Phase 2)",
            ha="center", fontsize=13, weight="bold")
    ax.text(8, 9.0, "Data Lake HDFS + Parquet (Medallion Bronze/Silver/Gold) · Spark 4.1 (batch + Structured "
            "Streaming) · Kafka · MLflow · Airflow · Streamlit · Docker Compose — nguyên mẫu nghiên cứu",
            ha="center", fontsize=8.5, color="#555555")

    # batch lane
    ax.text(0.15, 8.5, "BATCH / OFFLINE", fontsize=9, weight="bold", color="#2F5597")
    box(ax, 0.2, 7.0, 1.9, 1.3, "PhysioNet 2019", ["40.336 PSV", "1.552.210 giờ"], COLORS["source"])
    box(ax, 2.5, 7.0, 2.0, 1.3, "HDFS Bronze/Silver", ["chuỗi gốc + lineage", "kiểu số, NaN→NULL"], COLORS["hdfs"])
    box(ax, 4.9, 7.0, 2.4, 1.3, "Gold features_p2", ["415 đặc trưng (window)", "preprocessor fit trên train"], COLORS["hdfs"])
    box(ax, 7.7, 7.0, 2.2, 1.3, "Snapshot Parquet", ["train/calib/promo/holdout", "replay (không nhãn)"], COLORS["spark"])
    box(ax, 10.3, 7.0, 2.6, 1.3, "Huấn luyện 6 model", ["LR·DT·RF·XGB·LGBM·CatBoost", "đơn máy (không phân tán)"],
        COLORS["model"])
    box(ax, 13.3, 7.0, 2.5, 1.3, "MLflow", ["Tracking + Registry", "@champion · @previous_champion"], COLORS["model"])
    for x0, x1 in ((2.1, 2.5), (4.5, 4.9), (7.3, 7.7), (9.9, 10.3), (12.9, 13.3)):
        arrow(ax, (x0, 7.65), (x1, 7.65))

    # streaming lane
    ax.text(0.15, 6.35, "STREAMING / ONLINE", fontsize=9, weight="bold", color="#C55A11")
    box(ax, 0.2, 4.8, 1.9, 1.35, "Replay producer", ["cohort replay", "đồng hồ mô phỏng"], COLORS["source"])
    box(ax, 2.5, 4.8, 2.0, 1.35, "Kafka icu.vitals", ["key = patient_id", "KHÔNG có nhãn"], COLORS["kafka"])
    box(ax, 4.9, 4.8, 3.0, 1.35, "Structured Streaming", ["trạng thái/bệnh nhân · chống trùng",
                                                          "ghi HDFS Bronze/Silver/Gold stream"], COLORS["spark"])
    box(ax, 8.3, 4.8, 2.4, 1.35, "Champion (ghim)", ["models:/…@champion → 1 version", "READY rồi mới phát"],
        COLORS["model"])
    box(ax, 11.1, 4.8, 2.1, 1.35, "Cảnh báo", ["vượt ngưỡng lần đầu", "Kafka sepsis.alerts"], COLORS["kafka"])
    box(ax, 13.6, 4.8, 1.75, 1.35, "Streamlit", ["Real-time pipeline", "Model management"], COLORS["serve"])
    for x0, x1 in ((2.1, 2.5), (4.5, 4.9), (7.9, 8.3), (10.7, 11.1), (13.2, 13.6)):
        arrow(ax, (x0, 5.47), (x1, 5.47))
    arrow(ax, (14.55, 7.0), (9.5, 6.15), "pin version khi khởi động", dashed=True)

    # MLOps loop
    ax.text(0.15, 4.15, "VÒNG MLOps (nhãn trễ → retraining)", fontsize=9, weight="bold", color="#548235")
    box(ax, 0.2, 2.6, 1.9, 1.35, "Kafka icu.outcomes", ["nhãn sau xuất viện", "+ 6 giờ mô phỏng"], COLORS["kafka"])
    box(ax, 2.5, 2.6, 2.4, 1.35, "Outcome ledger", ["cổng kiểm định", "chống trùng / rò rỉ"], COLORS["spark"])
    box(ax, 5.3, 2.6, 2.6, 1.35, "Airflow DAG", ["discover → eligibility", "→ retrain → decide"], COLORS["serve"])
    box(ax, 8.3, 2.6, 2.6, 1.35, "Snapshot mới", ["đặc trưng HDFS Gold", "+ nhãn từ ledger"], COLORS["spark"])
    box(ax, 11.3, 2.6, 2.6, 1.35, "Champion–challenger", ["cùng cohort promotion", "promote / giữ / rollback"], COLORS["model"])
    for x0, x1 in ((2.1, 2.5), (4.9, 5.3), (7.9, 8.3), (10.9, 11.3)):
        arrow(ax, (x0, 3.27), (x1, 3.27))
    arrow(ax, (1.15, 4.8), (1.15, 3.95), "phát outcome", dashed=True)
    # register route runs along the right edge so it does not cross the streaming boxes
    ax.plot([13.9, 15.6], [3.27, 3.27], ls="--", color="#44546A", lw=1.4)
    arrow(ax, (15.6, 3.27), (15.6, 7.0), dashed=True)
    ax.text(15.65, 4.3, "đăng ký\nversion", fontsize=7.5, color="#333333")

    # infra strip
    box(ax, 0.2, 0.35, 15.6, 1.75, "Hạ tầng Docker Compose (một máy vật lý)",
        ["HDFS: 1 NameNode + 2 DataNode (replication 2)   ·   Spark standalone: 1 master + 2 worker   ·   "
         "Kafka KRaft   ·   MLflow (SQLite + artifact store)   ·   Airflow 3.2.2",
         "Profiles: (mặc định) HDFS + Spark  ·  streaming → Kafka  ·  jobs → spark-client  ·  mlops → MLflow + Airflow"],
        "#F2F2F2")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
