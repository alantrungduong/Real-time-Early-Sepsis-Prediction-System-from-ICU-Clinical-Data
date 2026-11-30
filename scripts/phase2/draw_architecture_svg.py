"""Draw the system architecture as SVG -> docs/figures/architecture_system.svg.

    python scripts/phase2/draw_architecture_svg.py            # SVG only
    python scripts/phase2/draw_architecture_svg.py --png      # + PNG via headless Chrome/Edge

The PNG (docs/figures/architecture_system.png) is what README.md shows, so the
picture does not depend on the fonts installed on the viewer's machine.
Every label states a fact taken from the code or docker/compose.yaml.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SVG_OUT = ROOT / "docs" / "figures" / "architecture_system.svg"
PNG_OUT = SVG_OUT.with_suffix(".png")
W, H = 1720, 1090
SHIFT = 40  # left margin that carries the replay -> outcomes route
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

# category -> accent colour
C = {
    "source": "#64748B", "storage": "#16A34A", "compute": "#EA580C", "messaging": "#0891B2",
    "ml": "#7C3AED", "orchestration": "#2563EB", "serving": "#E11D48",
}
INK, MUTED, LINE, PANEL = "#0F172A", "#475569", "#E2E8F0", "#F8FAFC"

out: list[str] = []


def text(x, y, s, size=12, weight=400, fill=MUTED, anchor="start", spacing=0, extra=""):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}"{ls}{extra}>{escape(s)}</text>')


def panel(y, h, num, title, note):
    out.append(f'<rect x="40" y="{y}" width="1540" height="{h}" rx="14" fill="{PANEL}" stroke="{LINE}"/>')
    out.append(f'<circle cx="68" cy="{y + 26}" r="12" fill="{INK}"/>')
    text(68, y + 30.5, str(num), 12, 700, "#FFFFFF", "middle")
    text(90, y + 31, title.upper(), 12.5, 700, INK, spacing=1.2)
    text(1556, y + 31, note, 12, 400, MUTED, "end")


def card(x, y, w, h, cat, tag, title, lines=(), chips=None, chip_arrows=False):
    col = C[cat]
    out.append(f'<g filter="url(#shadow)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" '
               f'fill="#FFFFFF" stroke="{LINE}"/></g>')
    out.append(f'<path d="M{x + 10},{y} H{x + w - 10} A10,10 0 0 1 {x + w},{y + 10} V{y + 4} H{x} V{y + 10} '
               f'A10,10 0 0 1 {x + 10},{y} Z" fill="{col}"/>')
    text(x + 16, y + 26, tag.upper(), 10.5, 700, col, spacing=0.9)
    text(x + 16, y + 49, title, 15.5, 650, INK)
    ty = y + 72
    if chips:
        cx = x + 16
        for i, (label, fill, fg) in enumerate(chips):
            cw = 6.6 * len(label) + 20
            out.append(f'<rect x="{cx}" y="{ty - 14}" width="{cw:.0f}" height="22" rx="11" fill="{fill}"/>')
            text(cx + cw / 2, ty + 1.5, label, 11.5, 600, fg, "middle")
            cx += cw + (20 if chip_arrows else 8)
            if chip_arrows and i < len(chips) - 1:
                text(cx - 10, ty + 2, "→", 13, 600, MUTED, "middle")
        ty += 26
    for line in lines:
        text(x + 16, ty, line, 12.5, 400, MUTED)
        ty += 19


def harrow(x1, x2, y, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    out.append(f'<line x1="{x1 + 4}" y1="{y}" x2="{x2 - 6}" y2="{y}" stroke="#64748B" stroke-width="1.8"'
               f'{dash} marker-end="url(#arrow)"/>')


def path(d, ctl=True):
    colour, marker = (C["ml"], "arrowml") if ctl else ("#64748B", "arrow")
    out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.8" stroke-dasharray="7 5" '
               f'stroke-linejoin="round" marker-end="url(#{marker})"/>')


def label_box(x, y, s, colour=C["ml"]):
    w = 6.9 * len(s) + 18
    out.append(f'<rect x="{x - w / 2:.0f}" y="{y - 13}" width="{w:.0f}" height="20" rx="10" fill="#FFFFFF" '
               f'stroke="{colour}" stroke-width="1"/>')
    text(x, y + 1.5, s, 11.5, 600, colour, "middle")


def build() -> str:
    out.clear()
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'font-family="{FONT}">')
    out.append('<defs>'
               '<filter id="shadow" x="-5%" y="-5%" width="110%" height="120%">'
               '<feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#0F172A" flood-opacity="0.08"/>'
               '</filter>'
               '<marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#64748B"/></marker>'
               f'<marker id="arrowml" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{C["ml"]}"/></marker>'
               '</defs>')
    out.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
    out.append(f'<g transform="translate({SHIFT},0)">')

    # header
    text(40, 52, "Real-time Early Sepsis Prediction System", 28, 750, INK)
    text(40, 80, "Big Data & MLOps architecture  ·  HDFS data lake (Medallion, Parquet)  ·  Spark 4.1  ·  Kafka  ·  "
                 "MLflow  ·  Airflow  ·  Streamlit", 14, 400, MUTED)
    out.append(f'<rect x="1352" y="34" width="228" height="30" rx="15" fill="#FEF2F2" stroke="#FECACA"/>')
    text(1466, 54, "Research prototype · not for clinical use", 11.5, 600, "#B91C1C", "middle")

    # ---- lane 1: batch
    y1 = 110
    panel(y1, 205, 1, "Batch data lake & model training", "offline · Spark batch on the HDFS data lake")
    cy = y1 + 52
    card(70, cy, 220, 130, "source", "Dataset", "PhysioNet 2019", ["40,336 patient PSV files", "1,552,210 ICU hours"])
    card(330, cy, 380, 130, "storage", "HDFS 3.4 · Parquet", "Medallion data lake",
         ["Bronze raw + lineage · Silver typed", "Gold: 415 window features / hour"],
         chips=[("Bronze", "#F3E3D3", "#8A5A2B"), ("Silver", "#E5E9EF", "#475569"), ("Gold", "#FBF0C9", "#8A6A00")],
         chip_arrows=True)
    card(750, cy, 210, 130, "compute", "Spark batch export", "Cohort snapshots",
         ["train · calib · promotion", "hold-out · replay pool", "Parquet"])
    card(1000, cy, 270, 130, "ml", "Python · single node", "Six-model comparison",
         ["LR · DT · RF · XGBoost", "LightGBM · CatBoost", "not distributed training"])
    card(1310, cy, 240, 130, "ml", "MLflow 3.11", "Tracking & Registry",
         ["experiments · metrics · artifacts", "aliases @champion", "@previous_champion"])
    for a, b in ((290, 330), (710, 750), (960, 1000), (1270, 1310)):
        harrow(a, b, cy + 65)

    # ---- lane 2: streaming
    y2 = 365
    panel(y2, 205, 2, "Real-time scoring", "online · replay of the corpus on a simulated clock")
    cy2 = y2 + 52
    card(70, cy2, 220, 130, "source", "Python producer", "Bedside replay",
         ["cohort replay", "simulated clock", "starts after READY signal"])
    card(330, cy2, 220, 130, "messaging", "Apache Kafka 3.9", "icu.vitals",
         ["key = patient_id", "vitals only — no labels"])
    card(590, cy2, 400, 130, "compute", "Spark Structured Streaming", "Stateful per-patient scoring",
         ["Bronze / Silver / Gold stream written to HDFS", "checkpoint + state on HDFS"],
         chips=[("per-patient state", "#FFEDD5", "#9A3412"), ("dedup", "#FFEDD5", "#9A3412"),
                ("pinned champion", "#EDE9FE", "#5B21B6")])
    card(1030, cy2, 240, 130, "messaging", "Apache Kafka 3.9", "sepsis.alerts",
         ["first threshold crossing", "per patient, idempotent id"])
    card(1310, cy2, 240, 130, "serving", "Streamlit", "Monitoring dashboard",
         ["Real-time pipeline page", "Model management page"])
    for a, b in ((290, 330), (550, 590), (990, 1030), (1270, 1310)):
        harrow(a, b, cy2 + 65)

    # ---- lane 3: MLOps
    y3 = 620
    panel(y3, 205, 3, "MLOps loop: delayed labels → retraining", "Airflow-orchestrated · champion–challenger")
    cy3 = y3 + 52
    card(70, cy3, 220, 130, "messaging", "Apache Kafka 3.9", "icu.outcomes",
         ["labels after discharge", "+ 6 simulated hours"])
    card(330, cy3, 220, 130, "storage", "Parquet ledger", "Outcome gate",
         ["replay cohorts only", "episode ended + delay", "first outcome_id wins"])
    card(590, cy3, 400, 130, "orchestration", "Apache Airflow 3.2", "Retraining DAG",
         ["then publishes a report; every skip and", "every promotion decision is logged"],
         chips=[("discover", "#DBEAFE", "#1E40AF"), ("eligibility", "#DBEAFE", "#1E40AF"),
                ("retrain & decide", "#DBEAFE", "#1E40AF")], chip_arrows=True)
    card(1030, cy3, 240, 130, "storage", "Parquet · pyarrow", "Immutable snapshot",
         ["Gold features (from HDFS)", "+ labels from the ledger", "id = hash of patient set"])
    card(1310, cy3, 240, 130, "ml", "Champion–challenger", "Promotion decision",
         ["same promotion cohort", "promote · keep · rollback"])
    for a, b in ((290, 330), (550, 590), (990, 1030), (1270, 1310)):
        harrow(a, b, cy3 + 65)

    # ---- cross-lane control flows
    path(f"M1430,{cy + 130} V340 H790 V{cy2 - 2}")                    # MLflow -> streaming (pin)
    label_box(1110, 340, "loads the @champion version once at start-up")
    path(f"M70,{cy2 + 95} H22 V{cy3 + 65} H66", ctl=False)              # replay -> outcomes (left margin)
    my = (cy2 + 95 + cy3 + 65) / 2
    out.append(f'<text x="8" y="{my}" font-size="11.5" font-weight="600" fill="#64748B" text-anchor="middle" '
               f'transform="rotate(-90 8 {my})">emits delayed outcomes</text>')
    path(f"M1550,{cy3 + 65} H1600 V{cy + 65} H1556")                   # challenger -> registry
    out.append(f'<text x="1614" y="{(cy + cy3) / 2 + 65}" font-size="11.5" font-weight="600" fill="{C["ml"]}" '
               f'text-anchor="middle" transform="rotate(-90 1614 {(cy + cy3) / 2 + 65})">'
               'registers the new version · moves @champion</text>')

    # ---- infrastructure
    y4 = 870
    out.append(f'<rect x="40" y="{y4}" width="1540" height="150" rx="14" fill="#F1F5F9" stroke="{LINE}"/>')
    text(62, y4 + 31, "RUNTIME · DOCKER COMPOSE ON ONE PHYSICAL MACHINE", 12.5, 700, INK, spacing=1.2)
    text(1556, y4 + 31, "Ryzen 5 5500U · 23 GiB RAM · NVMe  ·  Streamlit runs on the host", 12, 400, MUTED, "end")
    infra = [
        ("storage", "HDFS 3.4.1", "1 NameNode + 2 DataNodes", "replication factor 2"),
        ("compute", "Spark 4.1.3 standalone", "1 master + 2 workers", "2 cores × 2 GB per worker"),
        ("messaging", "Kafka 3.9.1", "KRaft mode, 1 broker", "profile: streaming"),
        ("ml", "MLflow 3.11.1", "SQLite backend", "+ artifact store · profile: mlops"),
        ("orchestration", "Airflow 3.2.2", "retraining DAG", "profile: mlops"),
    ]
    x = 62
    for cat, name, l1, l2 in infra:
        out.append(f'<rect x="{x}" y="{y4 + 48}" width="288" height="84" rx="10" fill="#FFFFFF" stroke="{LINE}"/>')
        out.append(f'<circle cx="{x + 20}" cy="{y4 + 70}" r="6" fill="{C[cat]}"/>')
        text(x + 34, y4 + 75, name, 14, 650, INK)
        text(x + 20, y4 + 99, l1, 12.5, 400, MUTED)
        text(x + 20, y4 + 118, l2, 12.5, 400, MUTED)
        x += 302

    # ---- legend
    ly = 1056
    out.append(f'<line x1="40" y1="{ly}" x2="80" y2="{ly}" stroke="#64748B" stroke-width="1.8" marker-end="url(#arrow)"/>')
    text(90, ly + 4, "data flow", 12, 400, MUTED)
    out.append(f'<line x1="180" y1="{ly}" x2="220" y2="{ly}" stroke="{C["ml"]}" stroke-width="1.8" '
               f'stroke-dasharray="7 5" marker-end="url(#arrowml)"/>')
    text(230, ly + 4, "model management / control", 12, 400, MUTED)
    lx = 470
    for cat, name in (("source", "source"), ("storage", "storage"), ("compute", "compute"),
                      ("messaging", "messaging"), ("ml", "ML / registry"), ("orchestration", "orchestration"),
                      ("serving", "serving")):
        out.append(f'<rect x="{lx}" y="{ly - 6}" width="12" height="12" rx="3" fill="{C[cat]}"/>')
        text(lx + 18, ly + 4, name, 12, 400, MUTED)
        lx += 30 + 7.2 * len(name) + 18
    text(1580, ly + 4, "All figures measured; details in reports/ and docs/", 12, 400, MUTED, "end")
    out.append("</g></svg>")
    return "\n".join(out)


def to_png(svg: Path, png: Path, width: int = W, height: int = H) -> None:
    browsers = [shutil.which(n) for n in ("chrome", "msedge", "google-chrome", "chromium")]
    browsers += [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                 r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    exe = next((b for b in browsers if b and Path(b).is_file()), None)
    if not exe:
        sys.exit("no Chrome/Edge found for PNG export")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(f"<html><body style='margin:0'>{svg.read_text(encoding='utf-8')}</body></html>",
                        encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--screenshot={png}", f"--window-size={width},{height}", "--force-device-scale-factor=2",
                        page.as_uri()], check=True, capture_output=True, timeout=120)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", action="store_true")
    args = parser.parse_args()
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text(build(), encoding="utf-8")
    print(SVG_OUT)
    if args.png:
        to_png(SVG_OUT, PNG_OUT)
        print(PNG_OUT)


if __name__ == "__main__":
    main()
