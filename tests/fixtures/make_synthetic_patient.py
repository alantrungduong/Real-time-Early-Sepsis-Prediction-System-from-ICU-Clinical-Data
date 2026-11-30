"""Generate the SYNTHETIC test fixture ``sample_patient.psv``.

    python tests/fixtures/make_synthetic_patient.py

The file has the PhysioNet 2019 column layout (40 clinical columns + SepsisLabel),
54 hourly rows, plausible value ranges and realistic sparsity, but every value is
drawn from a seeded random generator. It contains no real patient data; it
replaces a de-identified PhysioNet record so the repository can be published
without raw patient files. Re-running the script reproduces the same bytes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SEED = 20261130
N_HOURS = 54
OUT = Path(__file__).with_name("sample_patient.psv")

# column: (low, high, fraction of hours observed)
VITALS = {"HR": (60, 120, 0.9), "O2Sat": (88, 100, 0.8), "Temp": (35.8, 38.9, 0.2), "SBP": (90, 160, 0.8),
          "MAP": (60, 110, 0.8), "DBP": (45, 90, 0.3), "Resp": (12, 30, 0.9), "EtCO2": (30, 45, 0.0)}
LABS = {"BaseExcess": (-6, 4), "HCO3": (18, 30), "FiO2": (0.21, 0.6), "pH": (7.30, 7.48), "PaCO2": (32, 50),
        "SaO2": (90, 100), "AST": (15, 80), "BUN": (8, 40), "Alkalinephos": (40, 140), "Calcium": (7.8, 10.2),
        "Chloride": (96, 110), "Creatinine": (0.6, 2.0), "Bilirubin_direct": (0.1, 0.6), "Glucose": (80, 200),
        "Lactate": (0.8, 3.5), "Magnesium": (1.6, 2.6), "Phosphate": (2.5, 4.8), "Potassium": (3.4, 5.2),
        "Bilirubin_total": (0.3, 1.8), "TroponinI": (0.01, 0.2), "Hct": (28, 44), "Hgb": (9, 15), "PTT": (25, 40),
        "WBC": (4, 16), "Fibrinogen": (200, 450), "Platelets": (120, 380)}
COLUMNS = [*VITALS, *LABS, "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS", "SepsisLabel"]


def _fmt(value: float) -> str:
    return "NaN" if np.isnan(value) else f"{value:.2f}".rstrip("0").rstrip(".")


def main() -> None:
    rng = np.random.default_rng(SEED)
    data = {}
    for name, (low, high, observed) in VITALS.items():
        values = rng.uniform(low, high, N_HOURS)
        values[rng.random(N_HOURS) >= observed] = np.nan
        data[name] = values
    for name, (low, high) in LABS.items():
        values = np.full(N_HOURS, np.nan)
        values[rng.choice(N_HOURS, size=2, replace=False)] = rng.uniform(low, high, 2)
        data[name] = values
    data["Age"] = np.full(N_HOURS, 67.0)
    data["Gender"] = np.full(N_HOURS, 1.0)
    data["Unit1"] = np.full(N_HOURS, np.nan)
    data["Unit2"] = np.full(N_HOURS, np.nan)
    data["HospAdmTime"] = np.full(N_HOURS, -12.0)
    data["ICULOS"] = np.arange(1, N_HOURS + 1, dtype=float)
    data["SepsisLabel"] = np.zeros(N_HOURS)
    lines = ["|".join(COLUMNS)]
    for i in range(N_HOURS):
        row = []
        for column in COLUMNS:
            value = data[column][i]
            row.append(str(int(value)) if column in ("ICULOS", "SepsisLabel") else _fmt(value))
        lines.append("|".join(row))
    OUT.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF on every OS -> identical bytes
    print(f"wrote {OUT} ({N_HOURS} synthetic hours)")


if __name__ == "__main__":
    main()
