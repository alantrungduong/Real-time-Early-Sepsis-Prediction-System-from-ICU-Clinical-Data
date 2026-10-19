"""Draw the system architecture diagram -> docs/figures/architecture.png.

    python scripts/bigdata/draw_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "figures" / "architecture.png"

COLORS = {
    "source": "#E8EEF4", "kafka": "#FDE7D6", "hdfs": "#DDEFE0", "spark": "#FFF3C4",
    "model": "#EADCF5", "serve": "#D9ECFA", "edge": "#44546A",
}


def box(ax, x, y, w, h, title, lines=(), color="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.2, edgecolor=COLORS["edge"], facecolor=color))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, weight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - 0.27 * i, line, ha="center", va="top", fontsize=7.6)


def arrow(ax, start, end, label="", style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12, linewidth=1.2,
                                 color=COLORS["edge"], linestyle="--" if dashed else "-"))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label, ha="center",
                fontsize=7, color="#333333")


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 8.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.text(7.5, 8.35, "Kiến trúc hệ thống cảnh báo sớm nhiễm khuẩn huyết thời gian thực",
            ha="center", fontsize=13, weight="bold")
    ax.text(7.5, 8.0, "Kafka · HDFS · Spark 4.1 (batch + Structured Streaming) · Docker Compose "
            "— nguyên mẫu nghiên cứu, không phải công cụ chẩn đoán", ha="center", fontsize=8.5, color="#555555")

    # ---- batch lane
    ax.text(0.15, 7.45, "LUỒNG BATCH", fontsize=9, weight="bold", color="#2F5597")
    box(ax, 0.2, 5.9, 1.9, 1.35, "PhysioNet 2019", ["40.336 file PSV", "1.552.210 giờ ICU"], COLORS["source"])
    box(ax, 2.5, 5.9, 1.9, 1.35, "HDFS Landing", ["hdfs dfs -put", "file gốc, nguyên trạng"], COLORS["hdfs"])
    box(ax, 4.8, 5.9, 1.9, 1.35, "Bronze", ["giá trị dạng chuỗi", "+ lineage"], COLORS["hdfs"])
    box(ax, 7.1, 5.9, 1.9, 1.35, "Silver", ["kiểu số, NaN→NULL", "khoá (patient_id, ICULOS)"], COLORS["hdfs"])
    box(ax, 9.4, 5.9, 2.1, 1.35, "Gold features", ["415 đặc trưng float32", "window theo bệnh nhân"], COLORS["hdfs"])
    box(ax, 11.9, 5.9, 2.9, 1.35, "Gold predictions", ["risk_score, prediction", "đánh giá hold-out"], COLORS["hdfs"])
    for x0, x1 in ((2.1, 2.5), (4.4, 4.8), (6.7, 7.1), (9.0, 9.4), (11.5, 11.9)):
        arrow(ax, (x0, 6.57), (x1, 6.57))

    # ---- streaming lane
    ax.text(0.15, 5.25, "LUỒNG STREAMING", fontsize=9, weight="bold", color="#C55A11")
    box(ax, 0.2, 3.6, 1.9, 1.45, "Bedside replay", ["stream_producer.py", "trùng lặp / đến muộn"], COLORS["source"])
    box(ax, 2.5, 3.6, 2.1, 1.45, "Kafka icu.vitals", ["4 partition", "khoá = patient_id"], COLORS["kafka"])
    box(ax, 5.0, 3.35, 3.4, 1.95, "Spark Structured Streaming",
        ["applyInPandasWithState theo bệnh nhân", "chống trùng, xử lý đến muộn",
         "checkpoint + state trên HDFS", "trigger 5 s"], COLORS["spark"])
    box(ax, 8.8, 3.6, 2.3, 1.45, "Silver / Gold stream", ["sự kiện hợp lệ", "điểm rủi ro mỗi giờ"], COLORS["hdfs"])
    box(ax, 11.5, 4.35, 3.3, 0.9, "Kafka sepsis.alerts", ["alert khi vượt ngưỡng"], COLORS["kafka"])
    box(ax, 11.5, 3.3, 3.3, 0.9, "Serving Parquet", ["theo micro-batch"], COLORS["serve"])
    arrow(ax, (2.1, 4.32), (2.5, 4.32))
    arrow(ax, (4.6, 4.32), (5.0, 4.32))
    arrow(ax, (8.4, 4.32), (8.8, 4.32))
    arrow(ax, (11.1, 4.6), (11.5, 4.8))
    arrow(ax, (11.1, 4.05), (11.5, 3.75))

    box(ax, 11.5, 1.95, 3.3, 1.0, "Streamlit dashboard", ["sự kiện, điểm rủi ro, alert, độ trễ"], COLORS["serve"])
    arrow(ax, (13.15, 3.3), (13.15, 2.95))

    # ---- shared model
    box(ax, 5.0, 1.95, 3.4, 1.0, "Model đóng băng",
        ["reference_baseline_v1 · ngưỡng 0.45", "dùng chung cho batch và streaming"], COLORS["model"])
    arrow(ax, (6.7, 2.95), (6.7, 3.35), dashed=True)

    # ---- infrastructure
    ax.text(0.15, 1.55, "HẠ TẦNG (Docker Compose, 1 máy)", fontsize=9, weight="bold", color="#385723")
    box(ax, 0.2, 0.15, 4.4, 1.2, "HDFS 3.4.1", ["1 NameNode + 2 DataNode", "replication 2"], COLORS["hdfs"])
    box(ax, 4.9, 0.15, 4.4, 1.2, "Spark 4.1.3 standalone", ["1 master + 2 worker × 2 core × 2 GB",
                                                           "driver: container spark-client"], COLORS["spark"])
    box(ax, 9.6, 0.15, 2.4, 1.2, "Kafka 3.9.1", ["KRaft, 1 broker"], COLORS["kafka"])
    box(ax, 12.3, 0.15, 2.5, 1.2, "Máy chủ", ["Ryzen 5 5500U", "23 GiB RAM · NVMe"], COLORS["source"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
