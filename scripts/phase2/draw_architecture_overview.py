"""High-level architecture overview with technology logos.

    python scripts/phase2/draw_architecture_overview.py --png

-> docs/figures/architecture_overview.svg (+ .png). Logos are Simple Icons
(CC0) in docs/figures/logos/; see the README there for trademark notes.
The detailed component diagram is scripts/phase2/draw_architecture_svg.py.
"""

from __future__ import annotations

import argparse
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.phase2.draw_architecture_svg import FONT, to_png  # noqa: E402

LOGOS = ROOT / "docs" / "figures" / "logos"
SVG_OUT = ROOT / "docs" / "figures" / "architecture_overview.svg"
W, H = 1720, 760
INK, MUTED, LINE = "#0F172A", "#475569", "#E2E8F0"
LOOP = "#7C3AED"

# slug -> brand colour (Simple Icons data)
BRAND = {"apachekafka": "#231F20", "apachespark": "#E25A1C", "apachehadoop": "#2C9BD6",
         "apacheparquet": "#50ABF1", "mlflow": "#0194E2", "apacheairflow": "#017CEE",
         "streamlit": "#FF4B4B", "docker": "#2496ED", "python": "#3776AB", "scikitlearn": "#F7931E"}
# Hadoop's brand hex (#66CCFF) is too light on white; a darker tint of the same hue is used.

# a simple ECG trace for the data source (no product logo)
ECG = "M1,13 H6 L8,8 L11,19 L14,3 L17,16 L19,13 H23"

STAGES = [
    ("#64748B", "Source", "ICU clinical data", [("ecg", None)], "PhysioNet / CinC 2019",
     ["40,336 ICU patients", "1,552,210 patient-hours", "vitals · labs · demographics", "replayed on a simulated clock"]),
    ("#0891B2", "Ingestion", "Event streaming", [("apachekafka", None), ("python", None)], "Apache Kafka · Python producer",
     ["icu.vitals — no labels", "icu.outcomes — delayed labels", "sepsis.alerts — risk alerts", "keyed by patient_id"]),
    ("#16A34A", "Storage", "HDFS data lake", [("apachehadoop", None), ("apacheparquet", None)], "Hadoop HDFS · Apache Parquet",
     ["Medallion architecture", "Bronze → Silver → Gold", "415 features / patient-hour", "replication factor 2"]),
    ("#EA580C", "Processing", "Batch & streaming", [("apachespark", None)], "Apache Spark",
     ["batch ETL & feature engineering", "Structured Streaming", "per-patient state · dedup", "standalone cluster, 2 workers"]),
    ("#7C3AED", "ML & MLOps", "Train · track · retrain", [("scikitlearn", None), ("mlflow", None), ("apacheairflow", None)],
     "scikit-learn · MLflow · Airflow",
     ["6 models (LR … CatBoost)", "registry, @champion alias", "Airflow retraining DAG", "champion–challenger promotion"]),
    ("#E11D48", "Serving", "Monitoring dashboard", [("streamlit", None)], "Streamlit",
     ["real-time risk scores", "alerts & latency", "model management", "research use only"]),
]

out: list[str] = []


def text(x, y, s, size=12, weight=400, fill=MUTED, anchor="start", spacing=0):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}"{ls}>{escape(s)}</text>')


def icon_path(slug: str) -> str:
    if slug == "ecg":
        return ECG
    raw = (LOGOS / f"{slug}.svg").read_text(encoding="utf-8")
    match = re.search(r'<path[^>]*\sd="([^"]+)"', raw)
    if not match or not re.fullmatch(r"[0-9MmLlHhVvCcSsQqTtAaZzEe.,\s+-]+", match.group(1)):
        raise ValueError(f"unexpected icon content: {slug}")
    return match.group(1)


def logo_tile(cx, cy, slug, size=58, glyph=32):
    x, y = cx - size / 2, cy - size / 2
    out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{size}" height="{size}" rx="14" fill="#FFFFFF" '
               f'stroke="{LINE}" filter="url(#soft)"/>')
    s = glyph / 24
    gx, gy = cx - glyph / 2, cy - glyph / 2
    if slug == "ecg":
        out.append(f'<path d="{ECG}" transform="translate({gx:.1f},{gy:.1f}) scale({s:.4f})" fill="none" '
                   f'stroke="#64748B" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    else:
        out.append(f'<path d="{icon_path(slug)}" transform="translate({gx:.1f},{gy:.1f}) scale({s:.4f})" '
                   f'fill="{BRAND[slug]}"/>')


def arrow_h(x1, x2, y):
    out.append(f'<line x1="{x1 + 5}" y1="{y}" x2="{x2 - 7}" y2="{y}" stroke="#94A3B8" stroke-width="2" '
               f'marker-end="url(#arr)"/>')


def loop(d):
    out.append(f'<path d="{d}" fill="none" stroke="{LOOP}" stroke-width="2" stroke-dasharray="7 5" '
               f'stroke-linejoin="round" marker-end="url(#arrloop)"/>')


def pill(cx, cy, s):
    w = 7.0 * len(s) + 24
    out.append(f'<rect x="{cx - w / 2:.1f}" y="{cy - 13}" width="{w:.1f}" height="26" rx="13" fill="#F5F3FF" '
               f'stroke="#C4B5FD"/>')
    text(cx, cy + 4.5, s, 12, 600, "#5B21B6", "middle")


def build() -> str:
    out.clear()
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'font-family="{FONT}">')
    out.append('<defs>'
               '<filter id="shadow" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="2" '
               'stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/></filter>'
               '<filter id="soft" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="1" '
               'stdDeviation="1.2" flood-color="#0F172A" flood-opacity="0.07"/></filter>'
               '<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#94A3B8"/></marker>'
               f'<marker id="arrloop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{LOOP}"/></marker>'
               '</defs>')
    out.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

    text(45, 56, "Real-time Early Sepsis Prediction System", 30, 750, INK)
    text(45, 86, "Architecture overview — from ICU data to real-time alerts, with an automated MLOps loop", 15, 400,
         MUTED)
    out.append('<rect x="1442" y="38" width="234" height="30" rx="15" fill="#FEF2F2" stroke="#FECACA"/>')
    text(1559, 58, "Research prototype · not for clinical use", 11.5, 600, "#B91C1C", "middle")

    cw, gap, x0, top, ch = 244, 34, 45, 125, 330
    centers = []
    for i, (col, stage, title, logos, names, bullets) in enumerate(STAGES):
        x = x0 + i * (cw + gap)
        cx = x + cw / 2
        centers.append(cx)
        out.append(f'<g filter="url(#shadow)"><rect x="{x}" y="{top}" width="{cw}" height="{ch}" rx="16" '
                   f'fill="#FFFFFF" stroke="{LINE}"/></g>')
        out.append(f'<path d="M{x + 16},{top} H{x + cw - 16} A16,16 0 0 1 {x + cw},{top + 16} V{top + 6} H{x} '
                   f'V{top + 16} A16,16 0 0 1 {x + 16},{top} Z" fill="{col}"/>')
        out.append(f'<circle cx="{x + 30}" cy="{top + 36}" r="13" fill="{col}"/>')
        text(x + 30, top + 40.5, f"{i + 1}", 13, 700, "#FFFFFF", "middle")
        text(x + 52, top + 41, stage.upper(), 12, 700, col, spacing=1.3)
        text(x + 20, top + 74, title, 18, 700, INK)
        n = len(logos)
        for j, (slug, _) in enumerate(logos):
            logo_tile(cx + (j - (n - 1) / 2) * 72, top + 125, slug)
        text(cx, top + 180, names, 12, 600, INK, "middle")
        out.append(f'<line x1="{x + 20}" y1="{top + 198}" x2="{x + cw - 20}" y2="{top + 198}" stroke="{LINE}"/>')
        for k, b in enumerate(bullets):
            by = top + 225 + k * 25
            out.append(f'<circle cx="{x + 25}" cy="{by - 4}" r="3" fill="{col}"/>')
            text(x + 36, by, b, 12.5, 400, MUTED)
        if i:
            arrow_h(x - gap, x, top + 125)

    # MLOps feedback loop (under the cards)
    bottom = top + ch
    c2, c4, c5 = centers[1], centers[3], centers[4]
    loop(f"M{c2},{bottom + 2} V{bottom + 78} H{c5 + 40} V{bottom + 4}")
    pill((c2 + c4) / 2 - 20, bottom + 78, "delayed outcomes trigger Airflow retraining")
    loop(f"M{c5 - 40},{bottom + 2} V{bottom + 38} H{c4} V{bottom + 4}")
    pill((c4 + c5) / 2 - 20, bottom + 38, "new @champion → streaming")

    # runtime strip
    ry = bottom + 120
    out.append(f'<rect x="45" y="{ry}" width="1630" height="96" rx="16" fill="#F8FAFC" stroke="{LINE}"/>')
    logo_tile(95, ry + 48, "docker", 60, 36)
    text(140, ry + 42, "Docker Compose · one physical machine", 17, 700, INK)
    text(140, ry + 66, "Ryzen 5 5500U · 23 GiB RAM · NVMe — Streamlit runs on the host", 13, 400, MUTED)
    chips = [("HDFS 3.4.1", "#16A34A"), ("Spark 4.1.3", "#EA580C"), ("Kafka 3.9.1", "#0891B2"),
             ("MLflow 3.11.1", "#7C3AED"), ("Airflow 3.2.2", "#2563EB")]
    cx = 820
    for name, col in chips:
        w = 8.2 * len(name) + 44
        out.append(f'<rect x="{cx}" y="{ry + 30}" width="{w:.0f}" height="36" rx="18" fill="#FFFFFF" stroke="{LINE}"/>')
        out.append(f'<circle cx="{cx + 20}" cy="{ry + 48}" r="6" fill="{col}"/>')
        text(cx + 34, ry + 53, name, 13.5, 650, INK)
        cx += w + 14

    # legend + credit
    ly = ry + 130
    out.append(f'<line x1="45" y1="{ly}" x2="85" y2="{ly}" stroke="#94A3B8" stroke-width="2" marker-end="url(#arr)"/>')
    text(95, ly + 4.5, "data flow", 12.5)
    out.append(f'<line x1="190" y1="{ly}" x2="230" y2="{ly}" stroke="{LOOP}" stroke-width="2" stroke-dasharray="7 5" '
               f'marker-end="url(#arrloop)"/>')
    text(240, ly + 4.5, "MLOps loop", 12.5)
    text(1675, ly + 4.5, "Logos are trademarks of their respective owners · icons: Simple Icons (CC0)", 11.5, 400,
         "#94A3B8", "end")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", action="store_true")
    args = parser.parse_args()
    SVG_OUT.write_text(build(), encoding="utf-8")
    print(SVG_OUT)
    if args.png:
        png = SVG_OUT.with_suffix(".png")
        to_png(SVG_OUT, png, W, H)
        print(png)


if __name__ == "__main__":
    main()
